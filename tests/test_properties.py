"""Property-based tests for publication safety, padding invariants, and architecture shapes."""

from __future__ import annotations

import json
import math
import os
import tempfile
from collections.abc import Callable
from importlib import import_module
from pathlib import Path
from typing import Literal, cast

import numpy as np
import pytest
from _reference_checkpoint import write_native_checkpoint
from hypothesis import given, settings
from hypothesis import strategies as st
from medmlx_core.errors import AssetNotReadyError, InvalidInputError
from medmlx_core.runtime import import_mlx
from PIL import Image

from radimagenet_mlx import (
    RadImageNetDenseNet121Mlx,
    RadImageNetInceptionResNetV2Mlx,
    RadImageNetInceptionV3Mlx,
    RadImageNetMlx,
    RadImageNetResNet50Mlx,
    medmlx,
)
from radimagenet_mlx._typing import FloatArray, HostArray, JsonValue, ModelConfig, WeightSpec
from radimagenet_mlx.graph import (
    ARCHITECTURES,
    Architecture,
    Conv,
    GlobalPool,
    Graph,
    Inference,
    Input,
    Merge,
    Node,
    Pad,
    Padding,
    Pool,
    pair,
    parse_graph,
)

FIXTURES = Path(__file__).parent / "fixtures"
ARTIFACT_ROLES = ("features", "spatial_features", "predictions", "metadata")


class _StubEncoder:
    """Fast deterministic encoder stand-in exercising public ``medmlx.run`` publication."""

    def __init__(
        self, checkpoint: Path, *, architecture: Architecture | None = None,
        compile_graph: bool = True,
    ) -> None:
        del checkpoint, architecture, compile_graph
        has_classifier = self._has_classifier
        self.graph = Graph(
            architecture=Architecture.RESNET50,
            nodes=(Node("input_1", Input((224, 224)), ()),),
            input="input_1",
            output="predictions" if has_classifier else "conv5_block3_out",
            spatial="conv5_block3_out",
            channels=2048,
        )
        self._has_classifier_flag = has_classifier

    _has_classifier: bool = False

    def features(self, images: HostArray) -> FloatArray:
        return np.ones((images.shape[0], 2048), dtype=np.float32)

    def extract(self, images: HostArray) -> Inference:
        batch = images.shape[0]
        spatial = np.ones((batch, 7, 7, 2048), dtype=np.float32)
        feats = np.ones((batch, 2048), dtype=np.float32)
        preds = np.ones((batch, 10), dtype=np.float32) if self._has_classifier_flag else None
        return Inference(spatial, feats, preds)


def _make_stub_class(*, has_classifier: bool) -> type[_StubEncoder]:
    """Return a stub class with fixed ``has_classifier`` setting."""

    class _ConfiguredStub(_StubEncoder):
        _has_classifier = has_classifier

    return _ConfiguredStub


def _expected_spatial_shape(
    graph: Graph, batch: int, height: int, width: int
) -> tuple[int, int, int, int]:
    """Propagate spatial ``(B, H, W, C)`` dimensions through the parsed graph."""
    shapes: dict[str, tuple[int, int, int, int]] = {}
    for node in graph.nodes:
        op = node.operation
        if isinstance(op, Input):
            shapes[node.name] = (batch, height, width, 3)
            continue
        incoming = [shapes[edge.source] for edge in node.inputs]
        b, h, w, c = incoming[0]
        if isinstance(op, Conv):
            if op.padding == Padding.SAME:
                oh = math.ceil(h / op.stride[0])
                ow = math.ceil(w / op.stride[1])
            else:
                oh = (h - op.kernel[0]) // op.stride[0] + 1
                ow = (w - op.kernel[1]) // op.stride[1] + 1
            shapes[node.name] = (b, oh, ow, op.channels)
        elif isinstance(op, Pool):
            if op.padding == Padding.SAME:
                oh = math.ceil(h / op.stride[0])
                ow = math.ceil(w / op.stride[1])
            else:
                oh = (h - op.kernel[0]) // op.stride[0] + 1
                ow = (w - op.kernel[1]) // op.stride[1] + 1
            shapes[node.name] = (b, oh, ow, c)
        elif isinstance(op, Pad):
            (top, bottom), (left, right) = op.widths
            shapes[node.name] = (b, h + top + bottom, w + left + right, c)
        elif isinstance(op, Merge):
            out_c = sum(item[3] for item in incoming) if op.concatenate else c
            shapes[node.name] = (b, h, w, out_c)
        elif isinstance(op, GlobalPool):
            shapes[node.name] = (b, 1, 1, c) if op.keepdims else (b, c, 1, 1)
        else:
            shapes[node.name] = (b, h, w, c)
    return shapes[graph.spatial]


@pytest.fixture(scope="session")
def all_architecture_checkpoints(
    tmp_path_factory: pytest.TempPathFactory,
) -> dict[Architecture, tuple[Path, Graph]]:
    """Materialize seeded native checkpoints for all four RadImageNet backbones."""
    root = tmp_path_factory.mktemp("arch-checkpoints")
    checkpoints: dict[Architecture, tuple[Path, Graph]] = {}
    for family in Architecture:
        with np.load(FIXTURES / f"application_{family}_spatial.npz", allow_pickle=False) as saved:
            config = cast(ModelConfig, json.loads(saved["model_config"].item()))
            specs = cast(list[WeightSpec], json.loads(saved["weight_specs"].item()))
            seed = int(saved["seed"].item())
        path = root / f"{family}.safetensors"
        write_native_checkpoint(path, config, specs, seed)
        graph = parse_graph(cast(JsonValue, config))
        checkpoints[family] = (path, graph)
    return checkpoints


@settings(max_examples=40, deadline=None)
@given(
    existing_mask=st.lists(st.booleans(), min_size=4, max_size=4),
    selection=st.sampled_from(["all", "pooled"]),
    has_classifier=st.booleans(),
    failure_mode=st.sampled_from(["none", "replace", "unlink"]),
    failure_index=st.integers(min_value=0, max_value=3),
    trap_symlink=st.booleans(),
)
def test_run_publication_isolation_and_rollback(
    existing_mask: list[bool],
    selection: Literal["all", "pooled"],
    has_classifier: bool,
    failure_mode: Literal["none", "replace", "unlink"],
    failure_index: int,
    trap_symlink: bool,
) -> None:
    """Commit 7c1cc57/e8af53b: protect symlinks, remove stale files, and roll back failures."""
    from radimagenet_mlx import mlx_model

    with tempfile.TemporaryDirectory() as raw_root, pytest.MonkeyPatch.context() as mp:
        root = Path(raw_root)
        weights = root / "weights"
        weights.mkdir()
        (weights / medmlx.CHECKPOINT_FILES[Architecture.RESNET50]).write_bytes(b"ckpt")
        image = root / "input.png"
        Image.new("RGB", (16, 16), color=(12, 34, 56)).save(image)

        output = root / "out"
        output.mkdir()
        victim = root / "victim.json"
        victim.write_bytes(b"untouched-victim")
        if trap_symlink:
            (output / f".{os.getpid()}.features.json").symlink_to(victim)

        targets = {role: output / filename for role, filename in medmlx.OUTPUT_FILES.items()}
        prior: dict[Path, bytes] = {}
        for role, present in zip(ARTIFACT_ROLES, existing_mask, strict=True):
            if present:
                payload = f"prior-{role}".encode()
                targets[role].write_bytes(payload)
                prior[targets[role]] = payload

        mp.setattr(mlx_model, "RadImageNetMlx", _make_stub_class(has_classifier=has_classifier))

        expected_writes = ["features"]
        if selection == "all":
            expected_writes.append("spatial_features")
            if has_classifier:
                expected_writes.append("predictions")
        expected_writes.append("metadata")
        expected_removals = [
            targets[role]
            for role in ARTIFACT_ROLES
            if role not in expected_writes and targets[role].exists()
        ]

        should_fail = (
            (failure_mode == "replace" and failure_index < len(expected_writes))
            or (failure_mode == "unlink" and failure_index < len(expected_removals))
        )

        if failure_mode == "replace":
            orig_replace = os.replace
            seen_replaces = 0

            def failing_replace(src: Path, dst: Path) -> None:
                nonlocal seen_replaces
                if dst in targets.values():
                    if seen_replaces == failure_index:
                        seen_replaces += 1
                        raise OSError("injected replace failure")
                    seen_replaces += 1
                orig_replace(src, dst)

            mp.setattr(os, "replace", failing_replace)
        elif failure_mode == "unlink":
            orig_unlink = Path.unlink
            seen_unlinks = 0

            def failing_unlink(path: Path, missing_ok: bool = False) -> None:
                nonlocal seen_unlinks
                if path in expected_removals:
                    if seen_unlinks == failure_index:
                        seen_unlinks += 1
                        raise OSError("injected unlink failure")
                    seen_unlinks += 1
                orig_unlink(path, missing_ok=missing_ok)

            mp.setattr(Path, "unlink", failing_unlink)

        if should_fail:
            with pytest.raises(OSError, match="injected"):
                medmlx.run(
                    model="radimagenet-resnet50",
                    image_path=image,
                    output_dir=output,
                    weights_path=weights,
                    overwrite=True,
                    output_selection=selection,
                )
            for path in targets.values():
                if path in prior:
                    assert path.read_bytes() == prior[path]
                else:
                    assert not path.exists()
        else:
            result = medmlx.run(
                model="radimagenet-resnet50",
                image_path=image,
                output_dir=output,
                weights_path=weights,
                overwrite=True,
                output_selection=selection,
            )
            assert set(result["outputs"]) == set(expected_writes)
            for role in ARTIFACT_ROLES:
                if role in expected_writes:
                    assert targets[role].is_file()
                else:
                    assert not targets[role].exists()
            if selection == "pooled":
                assert result["details"].get("output_selection") == "pooled"

        assert victim.read_bytes() == b"untouched-victim"
        leftover_staging = [p for p in output.iterdir() if p.name.startswith(".medmlx-staging-")]
        assert leftover_staging == []


@settings(max_examples=25, deadline=None)
@given(
    count=st.integers(min_value=1, max_value=4),
    collision=st.sampled_from(["input_path", "input_hardlink", "output_dup", "output_hl"]),
    target_role=st.sampled_from(list(medmlx.OUTPUT_FILES.values())),
)
def test_batch_targets_aliasing_invariants(
    count: int,
    collision: Literal["input_path", "input_hardlink", "output_dup", "output_hl"],
    target_role: str,
) -> None:
    """Batch preflight rejects input/output collisions across generated cohort sizes."""
    if collision in {"output_dup", "output_hl"} and count < 2:
        count = 2
    with tempfile.TemporaryDirectory() as raw_root:
        root = Path(raw_root)
        weights = root / "weights"
        weights.mkdir()
        (weights / medmlx.CHECKPOINT_FILES[Architecture.RESNET50]).write_bytes(b"unread")
        images: list[Path] = []
        outputs: list[Path] = []
        for idx in range(count):
            img = root / f"img-{idx}.png"
            Image.new("RGB", (8, 8)).save(img)
            images.append(img)
            out_dir = root / f"out-{idx}"
            out_dir.mkdir()
            outputs.append(out_dir)

        if collision == "input_path":
            (outputs[0] / target_role).symlink_to(images[-1])
        elif collision == "input_hardlink":
            (outputs[0] / target_role).hardlink_to(images[-1])
        elif collision == "output_dup":
            outputs[1] = outputs[0]
        elif collision == "output_hl":
            existing = outputs[0] / target_role
            existing.write_bytes(b"old")
            (outputs[1] / "features.npy").hardlink_to(existing)

        loaded = medmlx.load_model(model="radimagenet-resnet50", weights_path=weights)
        with pytest.raises(InvalidInputError):
            list(loaded.run_batch(image_paths=images, output_dirs=outputs, overwrite=True))


@pytest.mark.metal
@settings(max_examples=50, deadline=None)
@given(
    size=st.integers(min_value=1, max_value=1024),
    kernel=st.integers(min_value=1, max_value=11),
    stride=st.integers(min_value=1, max_value=4),
)
def test_same_padding_widths_invariant(size: int, kernel: int, stride: int) -> None:
    """TensorFlow SAME padding places at most 1 extra pixel on the right and covers output."""
    mx = import_mlx()
    mlx_model = import_module("radimagenet_mlx.mlx_model")
    same_widths = cast(
        Callable[[object, tuple[int, int], tuple[int, int]], list[tuple[int, int]]],
        vars(mlx_model)["_same_padding_widths"],
    )
    probe = mx.zeros((1, size, size, 1), dtype=mx.float32)
    (before, after), _ = same_widths(probe, (kernel, kernel), (stride, stride))
    out_size = (size + stride - 1) // stride
    assert before >= 0 and after >= 0
    assert 0 <= after - before <= 1
    padded = before + size + after
    assert padded >= (out_size - 1) * stride + kernel
    if before + after > 0:
        assert (padded - kernel) // stride + 1 == out_size


@given(flag=st.booleans(), other=st.integers(min_value=1, max_value=16))
def test_pair_rejects_booleans(flag: bool, other: int) -> None:
    """graph.pair rejects booleans both directly and inside a two-element list."""
    with pytest.raises(ValueError):
        pair(flag)
    with pytest.raises(ValueError):
        pair([flag, other])
    assert pair(other) == (other, other)
    assert pair([other, other + 1]) == (other, other + 1)


@pytest.mark.metal
@pytest.mark.parametrize("family", list(Architecture))
@settings(max_examples=4, deadline=None)
@given(data=st.data())
def test_architecture_feature_shape_and_compiled_parity_invariants(
    all_architecture_checkpoints: dict[Architecture, tuple[Path, Graph]],
    family: Architecture,
    data: st.DataObject,
) -> None:
    """Spatial/pooled output shapes match graph topology across batches and resolutions."""
    spec = ARCHITECTURES[family]
    ckpt_path, graph = all_architecture_checkpoints[family]
    batch = data.draw(st.integers(min_value=1, max_value=3))
    height = data.draw(st.integers(min_value=spec.minimum_size, max_value=spec.minimum_size + 96))
    width = data.draw(st.integers(min_value=spec.minimum_size, max_value=spec.minimum_size + 96))

    rng = np.random.default_rng(batch * 100003 + height * 997 + width)
    images = rng.uniform(-1.0, 1.0, size=(batch, height, width, 3)).astype(np.float32)

    model = RadImageNetMlx(ckpt_path, architecture=family)
    expected_spatial = _expected_spatial_shape(graph, batch, height, width)

    extracted = model.extract(images)
    assert extracted.spatial.dtype == np.float32
    assert extracted.features.dtype == np.float32
    assert extracted.spatial.shape == expected_spatial
    assert extracted.features.shape == (batch, spec.channels)
    assert np.isfinite(extracted.spatial).all()
    assert np.isfinite(extracted.features).all()
    np.testing.assert_allclose(
        extracted.features, np.mean(extracted.spatial, axis=(1, 2)), rtol=1e-6, atol=1e-6
    )

    # Repeated calls hit the compiled graph cache and return identical shapes and values.
    np.testing.assert_array_equal(model.spatial_features(images), extracted.spatial)
    np.testing.assert_array_equal(model.features(images), extracted.features)


@pytest.mark.metal
def test_architecture_subclasses_enforce_expected_family(
    all_architecture_checkpoints: dict[Architecture, tuple[Path, Graph]],
) -> None:
    """Public architecture subclasses accept their own family and reject others."""
    classes: dict[Architecture, Callable[[Path], RadImageNetMlx]] = {
        Architecture.RESNET50: RadImageNetResNet50Mlx,
        Architecture.DENSENET121: RadImageNetDenseNet121Mlx,
        Architecture.INCEPTIONV3: RadImageNetInceptionV3Mlx,
        Architecture.INCEPTIONRESNETV2: RadImageNetInceptionResNetV2Mlx,
    }
    for family, cls in classes.items():
        own_path, _ = all_architecture_checkpoints[family]
        instance = cls(own_path)
        assert instance.graph.architecture == family
        other = next(candidate for candidate in Architecture if candidate != family)
        other_path, _ = all_architecture_checkpoints[other]
        with pytest.raises(AssetNotReadyError):
            cls(other_path)
