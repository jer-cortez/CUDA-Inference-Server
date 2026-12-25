"""Image and manifest builders shared by the preprocessing tests."""

from __future__ import annotations

import io
import struct
import zlib

import numpy as np

RESNET = {
    "layout": "NCHW",
    "resize_shorter_edge": 232,
    "center_crop": 224,
    "scale": "RGB / 255",
    "mean": [0.485, 0.456, 0.406],
    "std": [0.229, 0.224, 0.225],
}


def plain(size, **changes) -> dict:
    """Settings that pass pixel values straight through at the given size."""
    return {
        "layout": "NCHW", "resize": size, "scale": "RGB",
        "mean": [0, 0, 0], "std": [1, 1, 1], **changes,
    }


def encode(pixels, format: str = "PNG", mode: str | None = None, **options) -> bytes:
    from PIL import Image

    image = Image.fromarray(np.asarray(pixels, dtype=np.uint8))
    if mode:
        image = image.convert(mode)
    buffer = io.BytesIO()
    image.save(buffer, format=format, **options)
    return buffer.getvalue()


def png_claiming(width: int, height: int) -> bytes:
    """A tiny PNG whose header declares any size, as a decompression bomb does."""
    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(
            ">I", zlib.crc32(kind + data)
        )

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(bytes(100))) + chunk(b"IEND", b"")
    )
