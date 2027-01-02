"""Native MLX implementation of RadImageNet.

Public names load on first access, so importing the package (or the medmlx
declaration in ``radimagenet_mlx.medmlx``) does not import MLX.
"""

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from radimagenet_mlx.features import POOLED_OUTPUT_LAYER as POOLED_OUTPUT_LAYER
    from radimagenet_mlx.features import global_average_pool as global_average_pool
    from radimagenet_mlx.graph import Architecture as Architecture
    from radimagenet_mlx.medmlx import load_model as load_model
    from radimagenet_mlx.medmlx import prepare_image as prepare_image
    from radimagenet_mlx.medmlx import run as run
    from radimagenet_mlx.mlx_model import OUTPUT_LAYER as OUTPUT_LAYER
    from radimagenet_mlx.mlx_model import RadImageNet as RadImageNet
    from radimagenet_mlx.mlx_model import (
        RadImageNetDenseNet121 as RadImageNetDenseNet121,
    )
    from radimagenet_mlx.mlx_model import (
        RadImageNetInceptionResNetV2 as RadImageNetInceptionResNetV2,
    )
    from radimagenet_mlx.mlx_model import (
        RadImageNetInceptionV3 as RadImageNetInceptionV3,
    )
    from radimagenet_mlx.mlx_model import RadImageNetResNet50 as RadImageNetResNet50

__version__ = "0.5.2"

_EXPORTS = {
    "Architecture": "radimagenet_mlx.graph",
    "RadImageNet": "radimagenet_mlx.mlx_model",
    "OUTPUT_LAYER": "radimagenet_mlx.mlx_model",
    "POOLED_OUTPUT_LAYER": "radimagenet_mlx.features",
    "RadImageNetDenseNet121": "radimagenet_mlx.mlx_model",
    "RadImageNetInceptionResNetV2": "radimagenet_mlx.mlx_model",
    "RadImageNetInceptionV3": "radimagenet_mlx.mlx_model",
    "RadImageNetResNet50": "radimagenet_mlx.mlx_model",
    "global_average_pool": "radimagenet_mlx.features",
    "run": "radimagenet_mlx.medmlx",
    "load_model": "radimagenet_mlx.medmlx",
    "prepare_image": "radimagenet_mlx.medmlx",
}

__all__ = [
    "OUTPUT_LAYER",
    "POOLED_OUTPUT_LAYER",
    "Architecture",
    "RadImageNet",
    "RadImageNetDenseNet121",
    "RadImageNetInceptionResNetV2",
    "RadImageNetInceptionV3",
    "RadImageNetResNet50",
    "global_average_pool",
    "load_model",
    "prepare_image",
    "run",
]


def __getattr__(name: str) -> object:
    """Load and cache a public export when first accessed."""
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module 'radimagenet_mlx' has no attribute {name!r}")
    value = getattr(import_module(module), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """Include lazy exports in interactive package discovery."""
    return sorted({*globals(), *_EXPORTS})
