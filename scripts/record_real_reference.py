"""Record pinned Keras image and graph outputs from a chest X-ray."""

from __future__ import annotations

import argparse
import gc
import importlib
import json
import tempfile
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Protocol, cast

import numpy as np
import numpy.typing as npt
from _reference_checkpoint import ModelConfig, WeightSpec
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests/fixtures"


class _ArchiveWriter(Protocol):
    def __call__(self, file: Path, **arrays: object) -> None: ...


class _KerasLayer(Protocol):
    def set_weights(self, weights: list[npt.NDArray[np.float32]]) -> None: ...


class _KerasTensor(Protocol):
    def numpy(self) -> npt.NDArray[np.float32]: ...


class _KerasModel(Protocol):
    def get_layer(self, name: str) -> _KerasLayer: ...
    def __call__(
        self, inputs: npt.NDArray[np.float32], *, training: bool = False
    ) -> _KerasTensor: ...


class _KerasModelClass(Protocol):
    def from_config(
        self, config: object, custom_objects: Mapping[str, object] | None = None
    ) -> _KerasModel: ...


class _KerasBackend(Protocol):
    def clear_session(self) -> None: ...


class _KerasModule(Protocol):
    __version__: str
    Model: _KerasModelClass
    backend: _KerasBackend
    applications: object


class _TensorFlowThreading(Protocol):
    def set_intra_op_parallelism_threads(self, num_threads: int) -> None: ...
    def set_inter_op_parallelism_threads(self, num_threads: int) -> None: ...


class _TensorFlowConfig(Protocol):
    threading: _TensorFlowThreading


class _ImageDataGenerator(Protocol):
    def flow_from_directory(
        self,
        directory: str,
        *,
        target_size: tuple[int, int],
        batch_size: int,
        class_mode: str | None,
        shuffle: bool,
        interpolation: str,
    ) -> Iterator[npt.NDArray[np.float32]]: ...


class _TensorFlowModule(Protocol):
    __version__: str
    config: _TensorFlowConfig


def seed_parameters(
    model: _KerasModel,
    specs: list[WeightSpec],
    seed: int,
    normalization_seed: int | None = None,
) -> None:
    """Populate Keras layers using the existing independent seeded-weight recipe."""
    rng = np.random.Generator(np.random.PCG64(seed))
    layers: dict[str, list[npt.NDArray[np.float32]]] = {}
    normalization_rng = (
        np.random.default_rng(normalization_seed) if normalization_seed is not None else None
    )
    for spec in specs:
        shape, key = spec["shape"], spec["key"]
        if normalization_rng is not None and key in {
            "gamma:0",
            "beta:0",
            "moving_mean:0",
            "moving_variance:0",
        }:
            low, high = (-0.2, 0.2) if key in {"beta:0", "moving_mean:0"} else (0.5, 1.5)
            values = normalization_rng.uniform(low, high, shape)
        elif key == "kernel:0":
            values = rng.normal(0.0, 1.0 / np.sqrt(np.prod(shape[:-1])), shape)
        elif key == "gamma:0":
            values = rng.uniform(0.8, 1.2, shape)
        elif key == "moving_variance:0":
            values = rng.uniform(0.7, 1.3, shape)
        else:
            values = rng.normal(0.0, 0.02, shape)
        layers.setdefault(spec["layer"], []).append(values.astype(np.float32))
    for name, values in layers.items():
        model.get_layer(name).set_weights(values)


def main() -> None:
    """Use the pinned Keras directory iterator and source graph on real frames."""
    keras = cast(_KerasModule, importlib.import_module("keras"))
    tf = cast(_TensorFlowModule, importlib.import_module("tensorflow"))
    custom_scale_layer = cast(
        object,
        importlib.import_module(
            "keras.src.applications.inception_resnet_v2"
        ).CustomScaleLayer,
    )
    preprocess_input = cast(
        object,
        importlib.import_module("keras.applications.imagenet_utils").preprocess_input,
    )
    data_gen_cls = cast(
        Callable[..., _ImageDataGenerator],
        importlib.import_module("tensorflow.keras.preprocessing.image").ImageDataGenerator,
    )
    savez = cast(_ArchiveWriter, np.savez_compressed)

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--xray", type=Path, default=Path.home() / ".cache/medmlx/test-data/chest_xray.jpg"
    )
    parser.add_argument("--output", type=Path, default=ROOT / "work/real-reference")
    args = parser.parse_args()
    if tf.__version__ != "2.20.0" or keras.__version__ != "3.15.0":
        raise ValueError("TensorFlow 2.20.0 and Keras 3.15.0 are required")
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    with np.load(FIXTURES / "keras_checkpoint.npz", allow_pickle=False) as checkpoint:
        metadata = cast(dict[str, object], json.loads(str(checkpoint["metadata"].item())))
    metadata["image_source"] = "chest X-ray"
    metadata.pop("input_seed", None)
    metadata.pop("slice_input_seed", None)
    shapes = {
        "rgb": (29, 17),
        "gray": (37, 23),
        "rgba": (19, 13),
        "rgb_same": (224, 224),
        "rgb_downsample": (266, 238),
        "slice_gray": (37, 23),
        "slice_rgba": (13, 9),
    }
    outputs: dict[str, object] = {
        "metadata": np.asarray(json.dumps(metadata, allow_nan=False)),
        "cases": np.asarray(list(shapes)),
    }
    with (
        Image.open(args.xray) as source,
        tempfile.TemporaryDirectory(prefix="radimagenet-xray-") as temp,
    ):
        root = Path(temp)
        for case, size in shapes.items():
            gray = source.convert("L").resize(size, Image.Resampling.LANCZOS)
            if "rgba" in case:
                image = gray.convert("RGBA")
            elif "rgb" in case:
                image = gray.convert("RGB")
            else:
                image = gray
            directory = root / case / "class"
            directory.mkdir(parents=True)
            image.save(directory / "image.png")
            outputs[f"png::{case}"] = np.frombuffer(
                (directory / "image.png").read_bytes(), dtype=np.uint8
            )
            iterator = data_gen_cls(
                preprocessing_function=preprocess_input,
                rescale=1.0 / 255.0,
            ).flow_from_directory(
                str(directory.parent),
                target_size=(224, 224),
                batch_size=1,
                class_mode=None,
                shuffle=False,
                interpolation="nearest",
            )
            outputs[f"prepared::{case}"] = next(iterator)
    savez(args.output / "keras_preprocessing.npz", **outputs)
    with np.load(FIXTURES / "keras_checkpoint.npz", allow_pickle=False) as checkpoint:
        config = cast(ModelConfig, json.loads(str(checkpoint["model_config"].item())))
        specs = cast(list[WeightSpec], json.loads(str(checkpoint["weight_specs"].item())))
        model = keras.Model.from_config(config["config"])
        seed_parameters(model, specs, int(checkpoint["weight_seed"].item()))
    for case, output in (
        ("rgb", "keras_resnet50_runner"),
        ("slice_gray", "keras_resnet50_runner_gray"),
    ):
        images = cast(npt.NDArray[np.float32], outputs[f"prepared::{case}"])
        spatial = model(images, training=False).numpy()
        pooled = np.mean(spatial, axis=(1, 2), dtype=np.float32)
        recorded_metadata = dict(metadata)
        savez(
            args.output / f"{output}.npz",
            metadata=json.dumps(recorded_metadata, allow_nan=False),
            images=images,
            spatial=spatial,
            pooled=pooled,
        )

    # The remaining full-graph references use the same source photograph at the
    # model-specific spatial sizes. All image-derived arrays stay outside Git.
    sizes = {
        "resnet50": (35, 49),
        "densenet121": (64, 80),
        "inceptionv3": (75, 91),
        "inceptionresnetv2": (75, 91),
    }
    with Image.open(args.xray) as source:
        for family, (height, width) in sizes.items():
            frame = np.asarray(source.convert("RGB").resize((width, height)), dtype=np.float32)
            images = frame[None] / np.float32(255.0) - np.float32(0.5)
            for suffix in ("spatial", "classifier"):
                name = f"application_{family}_{suffix}.npz"
                with np.load(FIXTURES / name, allow_pickle=False) as archive:
                    saved: dict[str, object] = {
                        key: archive[key]
                        for key in archive.files
                        if key not in {"images", "expected"}
                    }
                    raw_config = str(archive["model_config"].item())
                    raw_specs = str(archive["weight_specs"].item())
                    raw_meta = str(archive["metadata"].item())
                    seed = int(archive["seed"].item())
                config = cast(ModelConfig, json.loads(raw_config))
                model = keras.Model.from_config(
                    config["config"], custom_objects={"CustomScaleLayer": custom_scale_layer}
                )
                seed_parameters(model, cast(list[WeightSpec], json.loads(raw_specs)), seed)
                expected = model(images, training=False).numpy()
                metadata = cast(dict[str, object], json.loads(raw_meta))
                metadata["image_source"] = "chest X-ray"
                metadata.pop("input_seed", None)
                saved["metadata"] = np.asarray(json.dumps(metadata, allow_nan=False))
                savez(args.output / name, **saved, images=images, expected=expected)
                del model
                keras.backend.clear_session()
                gc.collect()
        for case, (batch, height, width), checkpoint_name in (
            ("square", (2, 32, 32), "keras_checkpoint"),
            ("small_rectangular", (1, 35, 49), "keras_checkpoint"),
            ("rectangular", (2, 35, 49), "keras_checkpoint"),
            ("initialized", (2, 64, 64), "keras_initialized_checkpoint"),
        ):
            frame = np.asarray(
                source.convert("RGB").resize((width, height)), dtype=np.float32
            ) / np.float32(255.0)
            if case == "rectangular":
                frame -= np.float32(0.5)
            images = np.stack([frame if index == 0 else frame[::-1] for index in range(batch)])
            with np.load(FIXTURES / f"{checkpoint_name}.npz", allow_pickle=False) as checkpoint:
                config = cast(ModelConfig, json.loads(str(checkpoint["model_config"].item())))
                normalization_seed = (
                    int(checkpoint["normalization_seed"].item())
                    if "normalization_seed" in checkpoint
                    else None
                )
                specs = cast(
                    list[WeightSpec], json.loads(str(checkpoint["weight_specs"].item()))
                )
                weight_seed = int(checkpoint["weight_seed"].item())
                metadata = cast(dict[str, object], json.loads(str(checkpoint["metadata"].item())))
            model = keras.Model.from_config(config["config"])
            seed_parameters(model, specs, weight_seed, normalization_seed)
            metadata["image_source"] = "chest X-ray"
            metadata.pop("input_seed", None)
            metadata.pop("slice_input_seed", None)
            spatial = model(images, training=False).numpy()
            pooled = np.mean(spatial, axis=(1, 2), dtype=np.float32)
            savez(
                args.output / f"keras_resnet50_{case}.npz",
                metadata=json.dumps(metadata, allow_nan=False),
                images=images,
                spatial=spatial,
                pooled=pooled,
            )
            del model
            keras.backend.clear_session()
            gc.collect()


if __name__ == "__main__":
    main()
