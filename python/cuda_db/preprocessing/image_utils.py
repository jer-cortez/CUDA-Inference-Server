"""Turn an uploaded JPEG or PNG into the tensor a model was trained on.

Every setting comes from the ``preprocessing`` section of the model's manifest,
because guessing them fails silently: a wrong crop or mean still produces a
correctly shaped tensor and a confident, wrong answer. Unknown or missing
settings are therefore errors at startup rather than defaults.

WHERE NORMALIZATION HAPPENS -- read before adding preprocessing anywhere else.
This module is the single place. The project also has a CUDA normalize kernel
(cpp/include/cuda_db/kernels/normalize.cuh), but it deliberately does NOT run in
the ONNX path: applying both would normalize twice.
"""

from __future__ import annotations

import io
import math
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

DEFAULT_MAX_IMAGE_PIXELS = 25_000_000

_COLOR_MODES = {"RGB": "RGB", "BGR": "RGB", "GRAY": "L"}
_INTERPOLATIONS = {
    "nearest": "NEAREST",
    "bilinear": "BILINEAR",
    "bicubic": "BICUBIC",
    "lanczos": "LANCZOS",
}
_KEYS = {
    "layout", "scale", "mean", "std", "interpolation",
    "resize", "resize_shorter_edge", "center_crop",
    "source",  # free-text note, not used
}


class ImageError(ValueError):
    """The uploaded image cannot be used. The message is safe to return."""

    status = 400


class UnsupportedImageFormat(ImageError):
    status = 415


class ImageTooLarge(ImageError):
    status = 413


@dataclass(frozen=True)
class ImagePreprocessor:
    """Validated settings; calling it converts encoded bytes to a flat tensor."""

    height: int
    width: int
    layout: str
    color: str
    divisor: float
    mean: tuple[float, ...]
    std: tuple[float, ...]
    interpolation: str
    # None means stretch straight to (height, width). Otherwise the shorter
    # edge is resized to this, keeping proportions, and the center is cropped.
    shorter_edge: int | None
    max_pixels: int = DEFAULT_MAX_IMAGE_PIXELS

    @classmethod
    def from_manifest(
        cls, settings: Any, *, max_pixels: int = DEFAULT_MAX_IMAGE_PIXELS
    ) -> "ImagePreprocessor":
        if not isinstance(settings, Mapping):
            raise ValueError("manifest preprocessing must be an object")
        unknown = sorted(set(settings) - _KEYS)
        if unknown:
            raise ValueError(f"unknown manifest preprocessing settings: {', '.join(unknown)}")

        color, slash, divisor = str(settings.get("scale")).partition(" / ")
        if color not in _COLOR_MODES or (slash and divisor != "255"):
            raise ValueError(
                'preprocessing scale must be RGB, BGR or GRAY, optionally followed by " / 255"'
            )
        layout = settings.get("layout")
        if layout not in {"NCHW", "NHWC"}:
            raise ValueError("preprocessing layout must be NCHW or NHWC")
        interpolation = settings.get("interpolation", "bilinear")
        if interpolation not in _INTERPOLATIONS:
            raise ValueError(
                f"preprocessing interpolation must be one of {', '.join(_INTERPOLATIONS)}"
            )

        channels = 1 if color == "GRAY" else 3
        mean = _numbers(settings, "mean", channels)
        std = _numbers(settings, "std", channels)
        if min(std) <= 0:
            raise ValueError("preprocessing std values must be positive")

        crops = "resize_shorter_edge" in settings or "center_crop" in settings
        if crops == ("resize" in settings):
            raise ValueError(
                "preprocessing needs either resize, or resize_shorter_edge with center_crop"
            )
        shorter_edge = None
        if crops:
            shorter_edge = settings.get("resize_shorter_edge")
            if not _is_size(shorter_edge):
                raise ValueError("preprocessing resize_shorter_edge must be a positive integer")
            height, width = _height_width(settings, "center_crop")
            if max(height, width) > shorter_edge:
                raise ValueError("preprocessing center_crop must fit in resize_shorter_edge")
        else:
            height, width = _height_width(settings, "resize")

        try:
            import PIL.Image  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "image uploads need Pillow; install it with: pip install pillow"
            ) from exc
        return cls(
            height=height,
            width=width,
            layout=layout,
            color=color,
            divisor=255.0 if slash else 1.0,
            mean=mean,
            std=std,
            interpolation=interpolation,
            shorter_edge=shorter_edge,
            max_pixels=max_pixels,
        )

    @property
    def input_shape(self) -> tuple[int, int, int]:
        """Per-image shape this produces, for checking against the model."""
        channels = len(self.mean)
        if self.layout == "NCHW":
            return (channels, self.height, self.width)
        return (self.height, self.width, channels)

    def __call__(self, data: bytes) -> np.ndarray:
        return self.normalize(self.decode(data))

    def decode(self, data: bytes) -> np.ndarray:
        """Decode, orient, resize and crop to an HWC uint8 array.

        Raises ImageError without echoing the decoder's own message, which can
        quote bytes from the upload.
        """
        from PIL import Image, ImageOps, UnidentifiedImageError

        try:
            # Restricting formats keeps Pillow's many rarely used parsers away
            # from untrusted bytes. Opening reads only the header.
            image = Image.open(io.BytesIO(data), formats=("JPEG", "PNG"))
        except UnidentifiedImageError:
            raise UnsupportedImageFormat("the body must be a JPEG or PNG image") from None
        except Image.DecompressionBombError:
            raise self._too_large() from None
        except Exception:
            raise ImageError("the image could not be read") from None

        with image:
            # Checked before decoding: a few kilobytes can expand to gigabytes.
            if image.width * image.height > self.max_pixels:
                raise self._too_large()
            if image.mode.startswith(("I", "F")):
                # Converting these to 8 bits clips instead of scaling.
                raise ImageError("16-bit grayscale images are not supported")
            try:
                # Phones store photos sideways plus a rotation tag.
                ImageOps.exif_transpose(image, in_place=True)
                pixels = image.convert(_COLOR_MODES[self.color])
            except Exception:
                raise ImageError("the image is damaged or incomplete") from None

        pixels = self._resize_and_crop(pixels)
        array = np.asarray(pixels, dtype=np.uint8)
        if array.ndim == 2:
            array = array[:, :, np.newaxis]
        return array[:, :, ::-1] if self.color == "BGR" else array

    def normalize(self, image_hwc: np.ndarray) -> np.ndarray:
        """Scale, normalize and lay out as the model expects, flattened."""
        scaled = image_hwc.astype(np.float32) / np.float32(self.divisor)
        normalized = (scaled - np.asarray(self.mean, dtype=np.float32)) / np.asarray(
            self.std, dtype=np.float32
        )
        if self.layout == "NCHW":
            normalized = np.transpose(normalized, (2, 0, 1))
        # Contiguous, or the binding would silently copy it again.
        return np.ascontiguousarray(normalized, dtype=np.float32).reshape(-1)

    def _resize_and_crop(self, image):
        from PIL import Image

        resample = Image.Resampling[_INTERPOLATIONS[self.interpolation]]
        if self.shorter_edge is None:
            return image.resize((self.width, self.height), resample)

        # Same rounding as torchvision's Resize and CenterCrop.
        short, long = sorted(image.size)
        scaled_long = int(self.shorter_edge * long / short)
        # A 1-pixel-wide strip passes the size check above but would grow
        # enormously when its short edge is scaled up.
        if self.shorter_edge * scaled_long > self.max_pixels:
            raise ImageTooLarge("the image is too long and narrow")
        if image.width <= image.height:
            size = (self.shorter_edge, scaled_long)
        else:
            size = (scaled_long, self.shorter_edge)
        image = image.resize(size, resample)
        left = round((image.width - self.width) / 2)
        top = round((image.height - self.height) / 2)
        return image.crop((left, top, left + self.width, top + self.height))

    def _too_large(self) -> ImageTooLarge:
        return ImageTooLarge(f"the image has more than {self.max_pixels} pixels")


def _is_size(value: Any) -> bool:
    return type(value) is int and value > 0


def _height_width(settings: Mapping[str, Any], name: str) -> tuple[int, int]:
    value = settings.get(name)
    pair = [value, value] if type(value) is int else value
    if not isinstance(pair, list) or len(pair) != 2 or not all(map(_is_size, pair)):
        raise ValueError(f"preprocessing {name} must be a positive integer or [height, width]")
    return pair[0], pair[1]


def _numbers(settings: Mapping[str, Any], name: str, count: int) -> tuple[float, ...]:
    values = settings.get(name)
    if (
        not isinstance(values, list)
        or len(values) != count
        or not all(type(value) in (int, float) and math.isfinite(value) for value in values)
    ):
        raise ValueError(f"preprocessing {name} must be a list of {count} number(s)")
    return tuple(float(value) for value in values)
