"""Write a minimal image classifier as ONNX bytes, with any shape.

Average-pools each channel and multiplies by a weight matrix, so the expected
output is one line of NumPy. Encoded by hand (ONNX is plain protobuf) because
the serving image that runs the GPU tests has neither onnx nor torch.
"""

from __future__ import annotations

import numpy as np

FLOAT, UINT8 = 1, 2


def _varint(value: int) -> bytes:
    out = bytearray()
    while value > 0x7F:
        out.append(value & 0x7F | 0x80)
        value >>= 7
    return bytes([*out, value])


def _field(number: int, value: int | str | bytes) -> bytes:
    if isinstance(value, int):
        return _varint(number << 3) + _varint(value)
    data = value.encode() if isinstance(value, str) else value
    return _varint(number << 3 | 2) + _varint(len(data)) + data


def _node(op: str, inputs: list[str], output: str) -> bytes:
    return b"".join(_field(1, name) for name in inputs) + _field(2, output) + _field(4, op)


def _value(name: str, shape: tuple[int | str, ...], dtype: int) -> bytes:
    dims = b"".join(
        _field(1, _field(1, size) if isinstance(size, int) else _field(2, size))
        for size in shape
    )
    return _field(1, name) + _field(2, _field(1, _field(1, dtype) + _field(2, dims)))


def weights(channels: int, classes: int) -> np.ndarray:
    rng = np.random.default_rng(7)
    return rng.standard_normal((channels, classes), dtype=np.float32)


def expected_output(image: np.ndarray, classes: int) -> np.ndarray:
    return image.mean(axis=(1, 2)) @ weights(image.shape[0], classes)


def classifier(
    channels: int,
    height: int | str,
    width: int | str,
    classes: int,
    *,
    batch: int | str = "batch",
    input_dtype: int = FLOAT,
) -> bytes:
    """Serialize the model. A string size becomes a dynamic dimension."""
    matrix = weights(channels, classes)
    initializer = (
        _field(1, channels) + _field(1, classes) + _field(2, FLOAT)
        + _field(8, "weights") + _field(9, matrix.astype("<f4").tobytes())
    )
    first = "image"
    nodes = []
    if input_dtype != FLOAT:
        to_float = _field(1, "to") + _field(3, FLOAT) + _field(20, 2)
        nodes.append(_node("Cast", ["image"], "as_float") + _field(5, to_float))
        first = "as_float"
    nodes += [
        _node("GlobalAveragePool", [first], "pooled"),
        _node("Flatten", ["pooled"], "flat"),
        _node("MatMul", ["flat", "weights"], "scores"),
    ]
    graph = (
        b"".join(_field(1, node) for node in nodes)
        + _field(2, "tiny_classifier")
        + _field(5, initializer)
        + _field(11, _value("image", (batch, channels, height, width), input_dtype))
        + _field(12, _value("scores", (batch, classes), FLOAT))
    )
    return _field(1, 8) + _field(7, graph) + _field(8, _field(1, "") + _field(2, 17))
