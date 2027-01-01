<div align="center">

# RadImageNet

Extract image features with four encoders trained on RadImageNet.

[![PyPI](https://img.shields.io/pypi/v/radimagenet-mlx)](https://pypi.org/project/radimagenet-mlx/)
[![Python](https://img.shields.io/pypi/pyversions/radimagenet-mlx)](https://pypi.org/project/radimagenet-mlx/)
[![Downloads](https://raw.githubusercontent.com/MedMLX/.github/badges/radimagenet-mlx.svg)](https://github.com/MedMLX/.github/blob/badges/README.md)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue)](https://github.com/MedMLX/radimagenet-mlx/blob/v0.5.1/LICENSE)
[![Apple Silicon](https://img.shields.io/badge/Apple_Silicon-MLX-black?logo=apple)](https://github.com/ml-explore/mlx)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97_Hugging_Face-weights-yellow)](https://huggingface.co/MedMLX/radimagenet-mlx)
[![MedMLX](https://img.shields.io/badge/MedMLX-A51C30)](https://github.com/MedMLX/medmlx)

<a href="https://medmlx.org/models/radimagenet-mlx/"><img src="https://raw.githubusercontent.com/MedMLX/radimagenet-mlx/main/docs/showcase.png" alt="RadImageNet ResNet50 7×7 spatial PCA, spatial feature energy and 2048-D pooled feature profile across a chest CT" width="100%"></a>

<sub>ResNet50 spatial and pooled features across 148 slices of a [LUNA16](https://doi.org/10.5281/zenodo.3723295) chest CT (Setio et al., 2017; CC BY 4.0, derived from [LIDC-IDRI](https://doi.org/10.7937/K9/TCIA.2015.LO9QL9SX), CC BY 3.0).</sub>

[Model guide](https://medmlx.org/models/radimagenet-mlx/) · [Get started with MedMLX](https://medmlx.org/get-started/) · [Weights](https://huggingface.co/MedMLX/radimagenet-mlx) · [Original model](https://github.com/BMEII-AI/RadImageNet)

</div>

| Input | Output |
| :--- | :--- |
| 2D image | Pooled and spatial features |

| Model | Backbone | Weights download | Peak MLX memory | Measured on |
| :--- | :--- | ---: | ---: | :--- |
| `radimagenet-densenet121` | DenseNet121 | 28 MB | 0.11 GB | 1929×2207 chest radiograph |
| `radimagenet-inceptionv3` | InceptionV3 | 87 MB | 0.18 GB | 1929×2207 chest radiograph |
| `radimagenet-resnet50` | ResNet50 | 94 MB | 0.19 GB | 1929×2207 chest radiograph |
| `radimagenet-inceptionresnetv2` | InceptionResNetV2 | 218 MB | 0.44 GB | 1929×2207 chest radiograph |

Each backbone downloads its own weights file. Peak memory is for a 1929×2207 chest radiograph.

## Install

Use Python 3.13 or 3.14 on an Apple Silicon Mac with Metal. In a fresh project folder,
create a virtual environment with [uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
uv venv --python 3.13
source .venv/bin/activate
uv pip install "radimagenet-mlx>=0.5.1"
```

## Run

Each backbone has its own model ID: `radimagenet-resnet50`, `radimagenet-densenet121`,
`radimagenet-inceptionv3` and `radimagenet-inceptionresnetv2`.

```python
from radimagenet_mlx import run

result = run(model="radimagenet-resnet50", image_path="image.png", output_dir="outputs")
print(result["outputs"]["features"])
```

Only the selected backbone's weights download from `MedMLX/radimagenet-mlx` on first
use; `medmlx setup radimagenet-resnet50`, from the [MedMLX](https://github.com/MedMLX/radimagenet-mlx#use-with-medmlx) install,
downloads them ahead of time. For local weights,
pass a folder containing the backbone's weights file as `weights_path`.

### Inputs and outputs

| Argument | Meaning |
| --- | --- |
| `model` | One of the four model IDs above |
| `image_path` | One Pillow-readable 2D image; a multi-frame file uses its first frame |
| `output_dir` | Directory for the outputs |
| `weights_path` | Optional folder containing the backbone's `.safetensors` file |
| `overwrite` | `False` by default, which refuses to replace existing outputs |
| `output_selection` | `"all"` (default), or `"pooled"` to write only `features.npy` and metadata |

| Output role | File | Contents |
| --- | --- | --- |
| `features` | `features.npy` | float32 `(1, C)` average-pooled vector |
| `spatial_features` | `spatial_features.npy` | float32 `(1, H, W, C)` last spatial map |
| `metadata` | `features.json` | Run metadata, also returned as `details` |

The result also holds an `artifacts` entry for each output: `feature_tensor` for the arrays and `report` for the metadata.

The published checkpoints declare 224×224 inputs:

| Backbone | Weights file | Pooled width | Spatial map | Map size |
| :--- | :--- | ---: | :--- | :--- |
| ResNet50 | `RadImageNet-ResNet50_notop.safetensors` | 2048 | `conv5_block3_out` | 7×7 |
| DenseNet121 | `RadImageNet-DenseNet121_notop.safetensors` | 1024 | `relu` | 7×7 |
| InceptionV3 | `RadImageNet-InceptionV3_notop.safetensors` | 2048 | `mixed10` | 5×5 |
| InceptionResNetV2 | `RadImageNet-IRV2_notop.safetensors` | 1536 | `conv_7b_ac` | 5×5 |

- A checkpoint with a classifier head also writes `predictions.npy`; the published
  encoders have none.
- **Preprocessing** follows the upstream RadImageNet example. `prepare_image`
  converts to RGB, resizes with nearest-neighbor interpolation and reverses the
  channels to BGR. It subtracts `[103.939, 116.779, 123.68]` before dividing by 255.
  Pass `size` as `(height, width)`. The result is float32 `(1, height, width, 3)`.
- Missing or unreadable images raise `InvalidInputError`; missing or mismatched weights
  raise `AssetNotReadyError`.

### Limits

- **8-bit images only:** an image with 16-bit, 32-bit or float pixels raises
  `InvalidInputError` naming its Pillow mode, because the RGB step would clip it to
  0–255. Save such images as 8-bit first. Release 0.5.1 does not catch 16-bit color TIFF
  files; the unreleased development version does.
- Output paths must differ from the input and from each other.

### Several images

`load_model` loads one backbone and keeps it loaded until closed. Its `run` takes the
same arguments as `run` without `model` and `weights_path`; `run_batch` streams
model batches with one output folder per image, each in the single-image format. It
checks every path first, publishes images in input order and keeps completed images if
a later one fails.

```python
from radimagenet_mlx import load_model

with load_model(model="radimagenet-resnet50") as model:
    for result in model.run_batch(
        image_paths=["slice1.png", "slice2.png"],
        output_dirs=["out/slice1", "out/slice2"],
        batch_size=2,
        output_selection="pooled",
    ):
        print(result["outputs"]["features"])
```

A checkpoint with a fixed batch size uses that size: it must not exceed `batch_size`
and must divide the number of images.

### Local weights

Download one of the [native weights](https://huggingface.co/MedMLX/radimagenet-mlx) and pass the folder that contains the file:

```python
from pathlib import Path

from huggingface_hub import hf_hub_download
from radimagenet_mlx import run

weights = hf_hub_download(
    "MedMLX/radimagenet-mlx", "RadImageNet-ResNet50_notop.safetensors",
    revision="7e0beddaf850a22e11e2fc0c34cb32d0c58632be",
)
result = run(
    model="radimagenet-resnet50",
    image_path="slice.png",
    weights_path=Path(weights).parent,
    output_dir="features",
)
print(result["outputs"]["features"])
```

`weights_path` is always a folder that holds the backbone's published file name, listed
above. The safetensors file must contain float32 MLX-layout weights and declarative
`model_config` graph metadata; its detected architecture must match `model`. The
published bundle contains four encoders without classification heads. Classifier
predictions require a checkpoint that includes a classifier.

### Python API

```python
from pathlib import Path
from radimagenet_mlx import RadImageNetResNet50Mlx, prepare_image

encoder = RadImageNetResNet50Mlx(Path("RadImageNet-ResNet50_notop.safetensors"))
images = prepare_image(Path("slice.png"))  # float32 NHWC, shape (1, 224, 224, 3)
features = encoder(images)  # (1, 2048)
spatial = encoder.spatial_features(images)  # (1, 7, 7, 2048)
```

- `RadImageNetMlx(checkpoint_file)` detects the architecture; the family classes also
  enforce it.
- `extract(images)` returns spatial features, pooled features and any classifier
  predictions in one pass, and `predict` refuses checkpoints without a classifier.
- `features_mlx(images)` takes a prepared MLX batch and returns pooled embeddings on device.
- Encoders take prepared `BxHxWx3` arrays and do not check them for finite values.
- Checkpoints without a fixed input size default to 224×224 for ResNet50 and
  DenseNet121 and 299×299 for the Inception families (minimum 32 and 75).
- The loader reads graph metadata and float32 tensors without running Keras or
  serialized Python.

## Use with MedMLX

Follow the [MedMLX MCP setup guide](https://github.com/MedMLX/medmlx/blob/main/docs/mcp.md) to run `radimagenet-resnet50`, `radimagenet-densenet121`, `radimagenet-inceptionv3` and `radimagenet-inceptionresnetv2` from an MCP client. Weights download on first use.

For the CLI and MCP server, install the `vision` group in an isolated tool
environment. Skip the install if you already have `medmlx[all,mcp]`.

```sh
uv tool install --python 3.13 "medmlx[vision,mcp]>=0.17.0"
medmlx doctor radimagenet-resnet50
medmlx describe radimagenet-resnet50
```

Load the pooled vector from `outputs/cli-features/features.npy`. Check the selected network in `outputs/cli-features/features.json`.

```sh
medmlx run radimagenet-resnet50 image_path=image.png output_selection=pooled \
  output_dir=outputs/cli-features
```

## License

[Apache-2.0](https://github.com/MedMLX/radimagenet-mlx/blob/v0.5.1/LICENSE). See [third-party notices](https://github.com/MedMLX/radimagenet-mlx/blob/v0.5.1/THIRD_PARTY_NOTICES.md). Model weights retain their publisher terms.
