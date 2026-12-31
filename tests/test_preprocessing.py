"""Pure NumPy/Pillow parity against recorded TensorFlow/Keras outputs."""

from __future__ import annotations

import os
import struct
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from _reference_checkpoint import load_reference
from medmlx_core.errors import InvalidInputError
from PIL import Image

from radimagenet_mlx import global_average_pool, prepare_image
from radimagenet_mlx._typing import FloatArray

FIXTURES = Path(__file__).parent / "fixtures"
INPUTS = load_reference(FIXTURES / "keras_preprocessing.npz")


@pytest.mark.parametrize("case", [str(case) for case in INPUTS["cases"]])
def test_prepare_image_matches_keras_directory_iterator(tmp_path: Path, case: str) -> None:
    """Compare image conversion and resizing with recorded Keras batches."""
    path = tmp_path / f"{case}.png"
    path.write_bytes(INPUTS[f"png::{case}"].tobytes())
    actual = prepare_image(path)
    expected = INPUTS[f"prepared::{case}"]
    assert actual.dtype == expected.dtype == np.float32
    assert actual.shape == expected.shape == (1, 224, 224, 3)
    assert np.array_equal(actual, expected), case


def test_rejects_16_bit_color(tmp_path: Path) -> None:
    """Pillow opens 16-bit color as an ordinary RGB image and keeps only the high byte."""
    png = tmp_path / "color.png"
    png.write_bytes(bytes.fromhex(
        "89504e470d0a1a0a0000000d4948445200000001000000011002000000c0e78f9d000000"
        "0f49444154789c63103209ab98b507000627026b0eded57a0000000049454e44ae426082"
    ))
    tif = tmp_path / "color.tif"
    Image.new("RGB", (16, 8)).save(tif)
    data = tif.read_bytes()
    # Relabel 16x8 pixels of 8 bits as 8x8 pixels of 16 bits, which Pillow cannot write.
    for before, after in (
        (struct.pack("<3H", 8, 8, 8), struct.pack("<3H", 16, 16, 16)),
        (struct.pack("<HHII", 256, 4, 1, 16), struct.pack("<HHII", 256, 4, 1, 8)),
    ):
        assert data.count(before) == 1
        data = data.replace(before, after)
    tif.write_bytes(data)
    for path in (png, tif):
        with pytest.raises(InvalidInputError, match="8-bit"):
            prepare_image(path)


def test_prepare_image_rejects_16_bit_radiograph(tmp_path: Path) -> None:
    """A 16-bit PNG made from a real radiograph raises instead of saturating to white."""
    xray = Path(
        os.environ.get("MEDMLX_TEST_XRAY", Path.home() / ".cache/medmlx/test-data/chest_xray.jpg")
    )
    if not xray.is_file():
        pytest.skip("sourced chest radiograph is not available")
    with Image.open(xray) as source:
        gray = np.asarray(source.convert("L"), dtype=np.uint16)
    path = tmp_path / "xray16.png"
    Image.fromarray(gray * 257).save(path)
    with pytest.raises(InvalidInputError, match=r"8-bit.*I;16"):
        prepare_image(path)


@pytest.mark.metal
@pytest.mark.parametrize("case", ["square", "rectangular", "singleton"])
def test_global_average_pool_matches_keras(case: str) -> None:
    """Compare spatial global-average pooling with recorded Keras outputs."""
    saved = load_reference(FIXTURES / "keras_pooling.npz")
    shape = tuple(saved[f"shape::{case}"])
    spatial = np.random.default_rng(saved[f"seed::{case}"].item()).uniform(0, 1, shape)
    actual = global_average_pool(spatial.astype(np.float32))
    expected = saved[f"pooled::{case}"]
    assert actual.dtype == expected.dtype == np.float32
    assert actual.shape == expected.shape
    # Different FP32 summation orders: observed max 6 ULP / 2.981e-7 absolute.
    # Bound: 5e-7 relative + 1e-7 absolute.
    np.testing.assert_allclose(actual, cast(FloatArray, expected), rtol=5e-7, atol=1e-7)

