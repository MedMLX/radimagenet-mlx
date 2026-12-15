"""Property-based tests for batch aliasing invariants and architecture shapes."""

from __future__ import annotations

import json
import math
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Literal, cast

import numpy as np
import pytest
from _reference_checkpoint import ModelConfig, WeightSpec, write_native_checkpoint
from hypothesis import given, settings
from hypothesis import strategies as st
from medmlx_core.errors import AssetNotReadyError, InvalidInputError
from PIL import Image

from radimagenet_mlx import (
    RadImageNetDenseNet121Mlx,
    RadImageNetInceptionResNetV2Mlx,
    RadImageNetInceptionV3Mlx,
    RadImageNetMlx,
    RadImageNetResNet50Mlx,
    medmlx,
)
from radimagenet_mlx._typing import JsonValue
from radimagenet_mlx.graph import (
    ARCHITECTURES,
    Architecture,
    Conv,
    GlobalPool,
    Graph,
    Input,
    Merge,
    Pad,
    Padding,
    Pool,
    parse_graph,
)

FIXTURES = Path(__file__).parent / "fixtures"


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
