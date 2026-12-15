"""Native Metal execution of four RadImageNet Keras graphs and supplied heads."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Literal, Protocol, cast

import numpy as np
from medmlx_core.errors import AssetNotReadyError
from medmlx_core.runtime import import_mlx
from medmlx_core.typing import ArrayLayer, MlxRuntime

from radimagenet_mlx._typing import FloatArray, HostArray
from radimagenet_mlx.checkpoint import load_native_checkpoint
from radimagenet_mlx.features import native_average_pool
from radimagenet_mlx.graph import (
    ARCHITECTURES,
    Activation,
    Architecture,
    BatchNorm,
    Conv,
    Dense,
    Dropout,
    GlobalPool,
    Inference,
    Input,
    Merge,
    Pad,
    Padding,
    Pool,
    ResidualScale,
)

if TYPE_CHECKING:
    from mlx.core import array

OUTPUT_LAYER = ARCHITECTURES[Architecture.RESNET50].spatial


_Output = Literal["pooled", "spatial", "predictions", "all"]


class PoolRuntime(Protocol):
    """Subset of ``mlx.nn`` used to construct average and max pooling layers."""

    def AvgPool2d(self, kernel: tuple[int, int], stride: tuple[int, int]) -> ArrayLayer:
        """Construct an MLX average-pooling layer."""
        ...

    def MaxPool2d(self, kernel: tuple[int, int], stride: tuple[int, int]) -> ArrayLayer:
        """Construct an MLX max-pooling layer."""
        ...


@cache
def _nn() -> PoolRuntime:
    return cast(PoolRuntime, import_module("mlx.nn"))


def _activation(value: array, kind: Activation, mx: MlxRuntime) -> array:
    """Apply the requested output activation to an MLX tensor."""
    if kind == Activation.RELU:
        return mx.maximum(value, 0)
    if kind == Activation.SOFTMAX:
        return mx.softmax(value, axis=-1)
    if kind == Activation.SIGMOID:
        return mx.sigmoid(value)
    return value


def _same_padding_widths(
    value: array, kernel: tuple[int, int], stride: tuple[int, int]
) -> list[tuple[int, int]]:
    """Return spatial TensorFlow ``SAME`` widths, placing the odd pixel after."""
    widths: list[tuple[int, int]] = []
    for size, window, step in zip(value.shape[1:3], kernel, stride, strict=True):
        total = max(((size + step - 1) // step - 1) * step + window - size, 0)
        widths.append((total // 2, total - total // 2))
    return widths


def _same_padding(
    value: array, kernel: tuple[int, int], stride: tuple[int, int], mx: MlxRuntime, fill: float = 0
) -> array:
    """Pad an NHWC tensor using TensorFlow SAME spatial widths."""
    widths = _same_padding_widths(value, kernel, stride)
    return mx.pad(value, [(0, 0), *widths, (0, 0)], constant_values=fill)


@cache
def _pool_layer(average: bool, kernel: tuple[int, int], stride: tuple[int, int]) -> ArrayLayer:
    """Return a cached MLX pooling layer for one static kernel and stride."""
    nn = _nn()
    return nn.AvgPool2d(kernel, stride) if average else nn.MaxPool2d(kernel, stride)


def _pool(value: array, op: Pool, pool: ArrayLayer, mx: MlxRuntime) -> array:
    """Apply VALID or TensorFlow-compatible SAME spatial pooling."""
    if op.padding == Padding.VALID:
        return pool(value)
    # TensorFlow excludes padded positions from AvgPool's divisor. MLX's
    # AvgPool includes zeros, so pool a validity mask with the same geometry.
    if not op.average:
        return pool(_same_padding(value, op.kernel, op.stride, mx, -float("inf")))
    valid = mx.ones((1, *value.shape[1:3], 1), dtype=value.dtype)
    numerator = pool(_same_padding(value, op.kernel, op.stride, mx))
    denominator = pool(_same_padding(valid, op.kernel, op.stride, mx))
    return numerator / denominator


@dataclass(frozen=True, slots=True)
class _ConvStep:
    op: Conv
    in_slots: tuple[int, ...]
    out_slot: int
    release_slots: tuple[int, ...]
    kernel: array
    bias: array | None


@dataclass(frozen=True, slots=True)
class _BatchNormStep:
    op: BatchNorm
    in_slots: tuple[int, ...]
    out_slot: int
    release_slots: tuple[int, ...]
    mean: array
    scale: array
    beta: array | None


@dataclass(frozen=True, slots=True)
class _PoolStep:
    op: Pool
    in_slots: tuple[int, ...]
    out_slot: int
    release_slots: tuple[int, ...]
    pool: ArrayLayer


@dataclass(frozen=True, slots=True)
class _DenseStep:
    op: Dense
    in_slots: tuple[int, ...]
    out_slot: int
    release_slots: tuple[int, ...]
    kernel: array
    bias: array | None


@dataclass(frozen=True, slots=True)
class _SimpleStep:
    op: Activation | Pad | Merge | ResidualScale | GlobalPool | Dropout
    in_slots: tuple[int, ...]
    out_slot: int
    release_slots: tuple[int, ...]


type _Step = _ConvStep | _BatchNormStep | _PoolStep | _DenseStep | _SimpleStep


def _apply_step(step: _Step, inputs: list[array], mx: MlxRuntime) -> array:
    """Evaluate one pre-resolved DAG step from its incoming MLX tensors."""
    value = inputs[0]
    if isinstance(step, _ConvStep):
        op = step.op
        padding = (0, 0)
        if op.padding == Padding.SAME:
            widths = _same_padding_widths(value, op.kernel, op.stride)
            if all(before == after for before, after in widths):
                # Convolution can read symmetric padding virtually instead
                # of materializing an additional activation tensor.
                padding = (widths[0][0], widths[1][0])
            else:
                value = mx.pad(value, [(0, 0), *widths, (0, 0)])
        value = mx.conv2d(value, step.kernel, stride=op.stride, padding=padding)
        if step.bias is not None:
            value = value + step.bias
        return _activation(value, op.activation, mx)
    if isinstance(step, _BatchNormStep):
        result = (value - step.mean) * step.scale
        return result + step.beta if step.beta is not None else result
    if isinstance(step, _PoolStep):
        return _pool(value, step.op, step.pool, mx)
    if isinstance(step, _DenseStep):
        value = value @ step.kernel
        if step.bias is not None:
            value = value + step.bias
        return _activation(value, step.op.activation, mx)
    op = step.op
    if isinstance(op, Activation):
        return _activation(value, op, mx)
    if isinstance(op, Pad):
        return mx.pad(value, [(0, 0), *op.widths, (0, 0)])
    if isinstance(op, Merge):
        return mx.concatenate(inputs, axis=-1) if op.concatenate else sum(inputs[1:], value)
    if isinstance(op, ResidualScale):
        return value + inputs[1] * op.scale
    if isinstance(op, GlobalPool):
        reduction = mx.mean if op.average else mx.max
        return reduction(value, axis=(1, 2), keepdims=op.keepdims)
    return value


class RadImageNetMlx:
    """Load a safetensors graph without importing TensorFlow.

    Inputs are prepared NHWC float32 arrays ``(B, H, W, 3)``: this class does no
    preprocessing, so pass the output of ``radimagenet_mlx.prepare_image`` (BGR,
    mean-subtracted, scaled by 1/255). ``features`` always extracts the backbone vector;
    ``predict`` requires a supplied Dense classifier. A no-top checkpoint never
    constructs or invents a classifier. Direct array inputs are cast to float32;
    the executor does not check for non-finite values or overflow during that cast.

    ``checkpoint`` is a local safetensors file with graph metadata.
    If ``architecture`` is given, the checkpoint must be that family. Raises
    ``AssetNotReadyError`` for an invalid checkpoint or a different family.
    """

    def __init__(
        self, checkpoint: Path, *, architecture: Architecture | None = None,
        compile_graph: bool = True,
    ) -> None:
        """Load a supported graph and prepare its MLX weights and normalization scales."""
        mx = import_mlx()
        self._mx = mx
        saved = load_native_checkpoint(checkpoint)
        if architecture is not None and saved.graph.architecture != architecture:
            raise AssetNotReadyError(f"Expected {architecture}, got {saved.graph.architecture}")
        self._compile_graph = compile_graph
        self.graph = saved.graph
        self.weights = saved.weights
        # Checkpoint parameters are fixed inference state. Preserve the original
        # subtract/scale/add order, while evaluating constant BN scales only once.
        self._batch_norm_scales: dict[str, array] = {}
        self._consumers = {node.name: 0 for node in self.graph.nodes}
        for node in self.graph.nodes:
            for edge in node.inputs:
                self._consumers[edge.source] += 1
            if isinstance(node.operation, BatchNorm):
                scale = mx.rsqrt(
                    self.weights[f"{node.name}/moving_variance"] + node.operation.epsilon
                )
                if node.operation.scale:
                    scale = scale * self.weights[f"{node.name}/gamma"]
                self._batch_norm_scales[node.name] = scale
        self._executors: dict[_Output, Callable[[array], tuple[array, ...]]] = {}
        mx.eval(*self.weights.values(), *self._batch_norm_scales.values())

    @property
    def has_classifier(self) -> bool:
        """Report whether the saved graph contains a Dense classifier."""
        return any(isinstance(node.operation, Dense) for node in self.graph.nodes)

    def _build_plan(
        self, target: str, *, keep_spatial: bool,
    ) -> tuple[tuple[_Step, ...], int, int]:
        """Compile a static slot-indexed DAG prefix up to ``target``."""
        slots: dict[str, int] = {self.graph.input: 0}
        consumers = self._consumers.copy()
        steps: list[_Step] = []
        spatial_slot: int | None = None
        for node in self.graph.nodes[1:]:
            name = node.name
            op = node.operation
            in_slots = tuple(slots[edge.source] for edge in node.inputs)
            out_slot = len(slots)
            slots[name] = out_slot
            if name == self.graph.spatial:
                spatial_slot = out_slot
            release: list[int] = []
            for edge in node.inputs:
                consumers[edge.source] -= 1
                source_slot = slots[edge.source]
                retain = keep_spatial and source_slot == spatial_slot
                if consumers[edge.source] == 0 and not retain:
                    release.append(source_slot)
            release_slots = tuple(release)
            if isinstance(op, Conv):
                step: _Step = _ConvStep(
                    op=op,
                    in_slots=in_slots,
                    out_slot=out_slot,
                    release_slots=release_slots,
                    kernel=self.weights[f"{name}/kernel"],
                    bias=self.weights.get(f"{name}/bias"),
                )
            elif isinstance(op, BatchNorm):
                step = _BatchNormStep(
                    op=op,
                    in_slots=in_slots,
                    out_slot=out_slot,
                    release_slots=release_slots,
                    mean=self.weights[f"{name}/moving_mean"],
                    scale=self._batch_norm_scales[name],
                    beta=self.weights[f"{name}/beta"] if op.center else None,
                )
            elif isinstance(op, Pool):
                step = _PoolStep(
                    op=op,
                    in_slots=in_slots,
                    out_slot=out_slot,
                    release_slots=release_slots,
                    pool=_pool_layer(op.average, op.kernel, op.stride),
                )
            elif isinstance(op, Dense):
                step = _DenseStep(
                    op=op,
                    in_slots=in_slots,
                    out_slot=out_slot,
                    release_slots=release_slots,
                    kernel=self.weights[f"{name}/kernel"],
                    bias=self.weights[f"{name}/bias"] if op.bias else None,
                )
            elif isinstance(op, Activation | Pad | Merge | ResidualScale | GlobalPool | Dropout):
                step = _SimpleStep(
                    op=op,
                    in_slots=in_slots,
                    out_slot=out_slot,
                    release_slots=release_slots,
                )
            else:
                raise ValueError(f"Unexpected graph operation: {op}")
            steps.append(step)
            if name == target:
                if spatial_slot is None:
                    raise ValueError("Saved output precedes its backbone features")
                return tuple(steps), out_slot, spatial_slot
        raise ValueError(f"Missing output tensor: {target}")

    def _executor_for(self, selection: _Output) -> Callable[[array], tuple[array, ...]]:
        """Cache one graph per requested result, including pooling inside that graph."""
        compiled = self._executors.get(selection)
        if compiled is not None:
            return compiled
        mx = self._mx
        classifier = selection in ("predictions", "all") and self.has_classifier
        target = self.graph.output if classifier else self.graph.spatial
        plan, target_slot, spatial_slot = self._build_plan(
            target, keep_spatial=selection == "all",
        )

        def execute(x: array) -> tuple[array, ...]:
            values: dict[int, array] = {0: x}
            for step in plan:
                inputs = [values[slot] for slot in step.in_slots]
                values[step.out_slot] = _apply_step(step, inputs, mx)
                for dead in step.release_slots:
                    del values[dead]
            output = values[target_slot]
            if selection == "pooled":
                return (native_average_pool(output, mx),)
            if selection == "all":
                spatial = values[spatial_slot]
                features = (spatial, native_average_pool(spatial, mx))
                return (*features, output) if classifier else features
            return (output,)

        compiled = mx.compile(execute) if self._compile_graph else execute
        self._executors[selection] = compiled
        return compiled

    def _forward(self, images: HostArray | array, selection: _Output) -> tuple[array, ...]:
        """Validate the prepared image batch and run the requested graph outputs."""
        mx = self._mx
        if images.ndim != 4 or images.shape[-1] != 3 or min(images.shape) <= 0:
            raise ValueError(f"RadImageNet MLX expects BxHxWx3, got {images.shape}")
        spec = self.graph.nodes[0].operation
        if not isinstance(spec, Input):
            raise ValueError("Graph must begin with its input node")
        if spec.batch is not None and spec.batch != images.shape[0]:
            raise ValueError(f"Checkpoint batch dimension is fixed: {spec.batch}")
        minimum = ARCHITECTURES[self.graph.architecture].minimum_size
        if min(images.shape[1:3]) < minimum:
            raise ValueError(f"{self.graph.architecture} requires spatial dimensions >= {minimum}")
        if any(
            size is not None and size != actual
            for size, actual in zip(spec.size, images.shape[1:3], strict=True)
        ):
            raise ValueError(f"Checkpoint input spatial shape is fixed: {spec.size}")
        compiled = self._executor_for(selection)
        if isinstance(images, np.ndarray):
            return compiled(mx.array(np.asarray(images, dtype=np.float32)))
        return compiled(images.astype(mx.float32))

    def spatial_features(self, images: HostArray) -> FloatArray:
        """Return the last spatial backbone tensor, float32 ``(B, H, W, C)``.

        ``C`` is 1024, 1536 or 2048 depending on the architecture.
        """
        output = self._forward(images, "spatial")[0]
        self._mx.eval(output)
        return np.asarray(output, dtype=np.float32).copy()

    def extract(self, images: HostArray) -> Inference:
        """Evaluate backbone features and a supplied classifier in one graph pass.

        Returns spatial ``(B, H, W, C)`` and pooled ``(B, C)`` float32 arrays, plus the
        classifier output ``(B, classes)`` when the checkpoint has one (else ``None``).
        """
        spatial, pooled, *classifier = self._forward(images, "all")
        self._mx.eval(spatial, pooled, *classifier)
        predictions = np.asarray(classifier[0], dtype=np.float32).copy() if classifier else None
        return Inference(
            np.asarray(spatial, dtype=np.float32).copy(),
            np.asarray(pooled, dtype=np.float32).copy(),
            predictions,
        )

    def features_mlx(self, images: array) -> array:
        """Return lazy float32 pooled embeddings on device for a prepared NHWC batch."""
        return self._forward(images, "pooled")[0]

    def features(self, images: HostArray) -> FloatArray:
        """Return global-average-pooled backbone features, float32 ``(B, C)``."""
        value = self._forward(images, "pooled")[0]
        self._mx.eval(value)
        return np.asarray(value, dtype=np.float32).copy()

    def predict(self, images: HostArray) -> FloatArray:
        """Return the supplied classifier's output, float32 ``(B, classes)``.

        Raises:
            AssetNotReadyError: If the checkpoint has no classifier (no-top).
        """
        if not self.has_classifier:
            raise AssetNotReadyError("This no-top checkpoint has no supplied trained classifier")
        output = self._forward(images, "predictions")[0]
        self._mx.eval(output)
        return np.asarray(output, dtype=np.float32).copy()

    def __call__(self, images: HostArray) -> FloatArray:
        """Return classifier output if the checkpoint has one, else pooled features."""
        return self.predict(images) if self.has_classifier else self.features(images)


class _ArchitectureEncoder(RadImageNetMlx):
    """``RadImageNetMlx`` bound to one declared architecture family."""

    _architecture: ClassVar[Architecture]

    def __init__(self, checkpoint: Path) -> None:
        """Load a checkpoint and require this encoder's declared architecture."""
        super().__init__(checkpoint, architecture=self._architecture)


class RadImageNetResNet50Mlx(_ArchitectureEncoder):
    """``RadImageNetMlx`` that rejects any checkpoint other than ResNet50."""

    _architecture = Architecture.RESNET50


class RadImageNetDenseNet121Mlx(_ArchitectureEncoder):
    """``RadImageNetMlx`` that rejects any checkpoint other than DenseNet121."""

    _architecture = Architecture.DENSENET121


class RadImageNetInceptionV3Mlx(_ArchitectureEncoder):
    """``RadImageNetMlx`` that rejects any checkpoint other than InceptionV3."""

    _architecture = Architecture.INCEPTIONV3


class RadImageNetInceptionResNetV2Mlx(_ArchitectureEncoder):
    """``RadImageNetMlx`` that rejects any checkpoint other than InceptionResNetV2."""

    _architecture = Architecture.INCEPTIONRESNETV2
