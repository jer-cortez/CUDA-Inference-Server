"""Validate a mounted model artifact without importing CUDA or ONNX."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_tensor(manifest: dict, field: str) -> None:
    """Require a named float32 tensor with a dynamic batch and fixed row shape."""
    tensor = manifest.get(field)
    if not isinstance(tensor, dict):
        raise ValueError(f"manifest {field} must be an object")
    if not isinstance(tensor.get("name"), str) or not tensor["name"]:
        raise ValueError(f"manifest {field} requires a tensor name")
    if tensor.get("dtype") != "float32":
        raise ValueError(f"manifest {field} dtype must be float32")
    shape = tensor.get("shape")
    if (
        not isinstance(shape, list)
        or len(shape) < 2
        or shape[0] != "batch"
        or not all(type(size) is int and size > 0 for size in shape[1:])
    ):
        raise ValueError(
            f'manifest {field} shape must be ["batch", ...] followed by positive sizes'
        )


def verify(model_path: Path, manifest_path: Path) -> dict:
    manifest = json.loads(manifest_path.read_text())
    if not isinstance(manifest, dict):
        raise ValueError("model manifest must be a JSON object")
    if manifest.get("schema_version") != 1:
        raise ValueError("unsupported model manifest schema")
    if not manifest.get("model_version"):
        raise ValueError("model_version is required")
    if manifest.get("file") != model_path.name:
        raise ValueError("manifest filename does not match model path")
    if not re.fullmatch(r"[0-9a-f]{64}", manifest.get("sha256", "")):
        raise ValueError("manifest requires a lowercase SHA-256 digest")
    check_tensor(manifest, "input")
    check_tensor(manifest, "output")
    if sha256(model_path) != manifest["sha256"]:
        raise ValueError("model SHA-256 does not match manifest")
    return manifest


if __name__ == "__main__":
    try:
        result = verify(
            Path(os.environ["CUDA_DB_MODEL_PATH"]),
            Path(os.environ["CUDA_DB_MODEL_MANIFEST"]),
        )
    except (KeyError, OSError, ValueError, TypeError) as exc:
        raise SystemExit(f"model validation failed: {exc}") from exc
    print(f"verified model {result['model_version']} sha256={result['sha256']}")
