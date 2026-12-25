"""Tests for manifest-driven image preprocessing. No GPU or model needed.

A mistake here still produces a correctly shaped tensor, so these check exact
values: channel order, crop position, scaling, and orientation.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("PIL", reason="Pillow is needed to decode images")

from cuda_db.preprocessing.image_utils import (
    ImageError,
    ImagePreprocessor,
    ImageTooLarge,
    UnsupportedImageFormat,
)

from .images import RESNET, encode, plain, png_claiming

RED_THEN_BLUE = [[[255, 0, 0], [0, 0, 255]]]  # one row, two pixels


def load(settings, **options):
    return ImagePreprocessor.from_manifest(settings, **options)


def test_resnet_settings_give_normalized_nchw():
    preprocess = load(RESNET)
    assert preprocess.input_shape == (3, 224, 224)
    tensor = preprocess(encode(np.full((300, 400, 3), (255, 0, 128))))
    assert tensor.shape == (3 * 224 * 224,)
    assert tensor.dtype == np.float32 and tensor.flags["C_CONTIGUOUS"]
    for plane, value, mean, std in zip(
        tensor.reshape(3, -1), (255, 0, 128), RESNET["mean"], RESNET["std"]
    ):
        np.testing.assert_allclose(plane, (value / 255 - mean) / std, rtol=1e-5)


@pytest.mark.parametrize(
    "changes,expected",
    [
        ({}, [255, 0, 0, 0, 0, 255]),
        ({"layout": "NHWC"}, [255, 0, 0, 0, 0, 255]),
        ({"scale": "BGR"}, [0, 255, 0, 0, 255, 0]),
        ({"scale": "BGR", "layout": "NHWC"}, [0, 0, 255, 255, 0, 0]),
        ({"scale": "RGB / 255"}, [1, 0, 0, 0, 0, 1]),
        ({"mean": [5, 0, 0], "std": [10, 1, 1]}, [25, -0.5, 0, 0, 0, 255]),
    ],
)
def test_channel_order_layout_and_scale(changes, expected):
    tensor = load(plain([1, 2], **changes))(encode(RED_THEN_BLUE))
    np.testing.assert_allclose(tensor, expected, atol=1e-5)


def test_grayscale_model():
    preprocess = load(plain([1, 2], scale="GRAY", mean=[0], std=[1]))
    assert preprocess.input_shape == (1, 1, 2)
    np.testing.assert_array_equal(preprocess(encode([[[9, 9, 9], [200, 200, 200]]])), [9, 200])


def test_center_crop_keeps_proportions_in_both_orientations():
    settings = plain(0, resize_shorter_edge=4, center_crop=[2, 4], interpolation="nearest")
    del settings["resize"]
    preprocess = load(settings)
    # Each column (then row) holds its own index; the short edge is already 4.
    wide = np.broadcast_to(np.arange(10)[None, :, None], (4, 10, 3))
    np.testing.assert_array_equal(preprocess(encode(wide)).reshape(3, 2, 4)[0], [[3, 4, 5, 6]] * 2)
    tall = wide.transpose(1, 0, 2)
    np.testing.assert_array_equal(
        preprocess(encode(tall)).reshape(3, 2, 4)[0], [[4] * 4, [5] * 4]
    )


@pytest.mark.parametrize("mode", ["L", "LA", "P", "RGBA", "1"])
def test_other_png_modes_become_rgb(mode):
    white = np.full((4, 4, 3), 255)
    np.testing.assert_array_equal(load(plain(4))(encode(white, mode=mode)), np.full(48, 255))


def test_phone_rotation_tag_is_applied():
    from PIL import Image

    exif = Image.Exif()
    exif[0x0112] = 3  # stored upside down
    data = encode(RED_THEN_BLUE, exif=exif)
    np.testing.assert_array_equal(load(plain([1, 2]))(data), [0, 255, 0, 0, 255, 0])


def test_rejects_other_formats_and_garbage():
    preprocess = load(plain(4))
    pixels = np.zeros((4, 4, 3))
    for data in (b"", b"not an image", encode(pixels, "GIF"), encode(pixels, "BMP")):
        with pytest.raises(UnsupportedImageFormat):
            preprocess(data)


@pytest.mark.parametrize("format", ["PNG", "JPEG"])
def test_rejects_truncated_images(format):
    data = encode(np.random.default_rng(0).integers(0, 255, (64, 64, 3)), format)
    with pytest.raises(ImageError, match="damaged|could not be read"):
        load(plain(4))(data[: len(data) // 2])


def test_rejects_16_bit_grayscale_instead_of_clipping():
    import io

    from PIL import Image

    buffer = io.BytesIO()
    Image.fromarray(np.full((4, 4), 40_000, dtype=np.uint16)).save(buffer, "PNG")
    with pytest.raises(ImageError, match="16-bit"):
        load(plain(4))(buffer.getvalue())


@pytest.mark.filterwarnings("ignore::PIL.Image.DecompressionBombWarning")
@pytest.mark.parametrize("side", [6_000, 10_000, 60_000])
def test_rejects_decompression_bombs_from_the_header(side):
    with pytest.raises(ImageTooLarge):
        load(RESNET)(png_claiming(side, side))


def test_rejects_strip_that_would_explode_when_resized():
    strip = encode(np.zeros((1, 20_000, 3)))
    with pytest.raises(ImageTooLarge, match="narrow"):
        load(RESNET)(strip)


def test_pixel_limit_is_configurable():
    data = encode(np.zeros((5, 5, 3)))
    load(plain(4), max_pixels=25)(data)
    with pytest.raises(ImageTooLarge, match="more than 24"):
        load(plain(4), max_pixels=24)(data)


@pytest.mark.parametrize(
    "changes,message",
    [
        ({"interpolaton": "bicubic"}, "unknown.*interpolaton"),
        ({"interpolation": "area"}, "interpolation"),
        ({"scale": "RGB / 127"}, "scale"),
        ({"scale": None}, "scale"),
        ({"layout": "CHW"}, "layout"),
        ({"mean": [0.5]}, "mean"),
        ({"mean": [float("nan")] * 3}, "mean"),
        ({"std": [1, 1, 0]}, "std"),
        ({"center_crop": 300}, "fit"),
        ({"center_crop": [224]}, "center_crop"),
        ({"resize_shorter_edge": True}, "resize_shorter_edge"),
        ({"resize": 224}, "either"),
    ],
)
def test_rejects_unclear_settings(changes, message):
    with pytest.raises(ValueError, match=message):
        load({**RESNET, **changes})


@pytest.mark.parametrize("missing", sorted(RESNET))
def test_rejects_missing_settings(missing):
    with pytest.raises(ValueError):
        load({key: value for key, value in RESNET.items() if key != missing})
