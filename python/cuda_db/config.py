"""Runtime settings, read from the environment.

Shared by the server and (later) the benchmark harness, so a batch-size-1
comparison run is just a different set of env vars against the same code path.
"""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass

from .preprocessing.image_utils import DEFAULT_MAX_IMAGE_PIXELS

# Geometry of the stub engine, which has no model to read it from. A real model
# supplies its own.
DEFAULT_INPUT_ELEMS = 3 * 224 * 224
DEFAULT_OUTPUT_ELEMS = 1000


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc


def _env_optional_int(name: str) -> int | None:
    return _env_int(name, 0) if os.environ.get(name) else None


def _env_shape(name: str) -> tuple[int, ...] | None:
    """Parse a comma-separated shape such as ``3,384,384``."""
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return None
    try:
        return tuple(int(part) for part in raw.split(","))
    except ValueError as exc:
        raise ValueError(
            f"{name} must be comma-separated integers such as 3,224,224, got {raw!r}"
        ) from exc


def _env_str(name: str, default: str) -> str:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return raw


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    normalized = raw.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(
        f"{name} must be one of true/false, 1/0, yes/no, or on/off, got {raw!r}"
    )


# Browsers send no path or trailing slash; plain http is for local preview only.
_ORIGIN_PATTERN = re.compile(
    r"https://[a-z0-9.-]+(:\d+)?|http://(localhost|127\.0\.0\.1)(:\d+)?"
)


@dataclass(frozen=True)
class RuntimeSettings:
    max_batch_size: int = 8
    # How long the first request in a batch waits for company. 0 starts it as soon
    # as the engine is free; requests that arrive meanwhile form the next batch.
    # Raising it helps only under steady heavy load (see docs/architecture.md).
    max_wait_ms: int = 0
    # Tensor geometry per request. Leave unset to use the model's own image
    # size and class count; anything set must agree with the model or startup
    # fails. input_shape excludes the batch dimension and is only required for
    # a model exported with a dynamic image size. After startup the server
    # holds a copy of these settings with the resolved values filled in.
    input_elems: int | None = None
    output_elems: int | None = None
    input_shape: tuple[int, ...] | None = None
    # Bounded on purpose: predict() releases the GIL, but every call still
    # funnels into one scheduler queue and one GPU, so more threads past this
    # buy queueing delay rather than throughput.
    executor_workers: int = 8
    # Path to the exported ONNX model. Empty selects the stub engine, which is
    # what keeps the server runnable (and the integration tests meaningful) on
    # a machine with no GPU or no exported model.
    model_path: str = ""
    # Manifest written next to the model at export. Its preprocessing section
    # is what enables POST /predict/image; everything else works without it.
    model_manifest: str = ""
    # Checked from the image header before decoding, because a small file can
    # expand to an enormous one.
    max_image_pixels: int = DEFAULT_MAX_IMAGE_PIXELS
    # Covers body upload, validation, executor queueing and native inference.
    request_timeout_ms: int = 30_000
    # Admission happens before the body is read, so this also bounds how many
    # large JSON bodies the process retains at once.
    max_inflight_requests: int = 16
    max_request_bytes: int = 4 * 1024 * 1024
    # Production guard: refuse inference unless a CUDA-backed ONNX runtime was
    # constructed and passed the startup probe. Local development keeps using
    # the stub by default.
    require_gpu: bool = False
    # Prediction endpoints can be protected with hashed bearer tokens.  The
    # deployment switch also forces authentication and removes interactive API
    # documentation; it intentionally does not imply require_gpu so production
    # security can be exercised on CPU-only hosts.
    require_auth: bool = False
    api_keys_file: str = ""
    deployment_mode: bool = False
    # Page origins allowed to use the keyless demo route. Empty turns it off.
    demo_origins: tuple[str, ...] = ()
    demo_visitor_per_minute: int = 10
    demo_total_per_minute: int = 60
    # Header holding the visitor's address when a proxy sits in front. Set it
    # only if that proxy overwrites the header, or visitors can forge it.
    demo_client_header: str = ""

    def __post_init__(self) -> None:
        if self.input_shape is not None:
            if not self.input_shape or min(self.input_shape) < 1:
                raise ValueError(
                    f"input_shape must contain positive sizes, got {self.input_shape}"
                )
            shape_elems = math.prod(self.input_shape)
            if self.input_elems not in (None, shape_elems):
                raise ValueError(
                    f"input_elems {self.input_elems} does not match input_shape "
                    f"{self.input_shape} ({shape_elems} values)"
                )
            object.__setattr__(self, "input_elems", shape_elems)
        if not self.model_path:
            if self.input_elems is None:
                object.__setattr__(self, "input_elems", DEFAULT_INPUT_ELEMS)
            if self.output_elems is None:
                object.__setattr__(self, "output_elems", DEFAULT_OUTPUT_ELEMS)
        positive = {
            "max_batch_size": self.max_batch_size,
            "input_elems": self.input_elems,
            "output_elems": self.output_elems,
            "executor_workers": self.executor_workers,
            "request_timeout_ms": self.request_timeout_ms,
            "max_inflight_requests": self.max_inflight_requests,
            "max_request_bytes": self.max_request_bytes,
            "max_image_pixels": self.max_image_pixels,
            "demo_visitor_per_minute": self.demo_visitor_per_minute,
            "demo_total_per_minute": self.demo_total_per_minute,
        }
        for name, value in positive.items():
            if value is not None and value < 1:
                raise ValueError(f"{name} must be >= 1, got {value}")
        if self.max_wait_ms < 0:
            raise ValueError(f"max_wait_ms must be >= 0, got {self.max_wait_ms}")
        for origin in self.demo_origins:
            if not _ORIGIN_PATTERN.fullmatch(origin):
                raise ValueError(
                    f"demo origin must look like https://example.com, got {origin!r}"
                )
        if self.require_gpu and not self.model_path:
            raise ValueError("require_gpu=true requires a non-empty model_path")
        if (self.require_auth or self.deployment_mode) and not self.api_keys_file:
            raise ValueError(
                "authentication requires a non-empty api_keys_file"
            )

    @property
    def auth_required(self) -> bool:
        """Whether prediction routes must authenticate."""
        return self.require_auth or self.deployment_mode

    @classmethod
    def from_env(cls) -> "RuntimeSettings":
        return cls(
            max_batch_size=_env_int("CUDA_DB_MAX_BATCH_SIZE", 8),
            max_wait_ms=_env_int("CUDA_DB_MAX_WAIT_MS", 0),
            input_elems=_env_optional_int("CUDA_DB_INPUT_ELEMS"),
            output_elems=_env_optional_int("CUDA_DB_OUTPUT_ELEMS"),
            input_shape=_env_shape("CUDA_DB_INPUT_SHAPE"),
            executor_workers=_env_int("CUDA_DB_EXECUTOR_WORKERS", 8),
            model_path=_env_str("CUDA_DB_MODEL_PATH", ""),
            model_manifest=_env_str("CUDA_DB_MODEL_MANIFEST", ""),
            max_image_pixels=_env_int("CUDA_DB_MAX_IMAGE_PIXELS", DEFAULT_MAX_IMAGE_PIXELS),
            request_timeout_ms=_env_int("CUDA_DB_REQUEST_TIMEOUT_MS", 30_000),
            max_inflight_requests=_env_int("CUDA_DB_MAX_INFLIGHT_REQUESTS", 16),
            max_request_bytes=_env_int("CUDA_DB_MAX_REQUEST_BYTES", 4 * 1024 * 1024),
            require_gpu=_env_bool("CUDA_DB_REQUIRE_GPU", False),
            require_auth=_env_bool("CUDA_DB_REQUIRE_AUTH", False),
            api_keys_file=_env_str("CUDA_DB_API_KEYS_FILE", ""),
            deployment_mode=_env_bool("CUDA_DB_DEPLOYMENT_MODE", False),
            demo_origins=tuple(
                part.strip()
                for part in _env_str("CUDA_DB_DEMO_ORIGINS", "").split(",")
                if part.strip()
            ),
            demo_visitor_per_minute=_env_int("CUDA_DB_DEMO_VISITOR_PER_MINUTE", 10),
            demo_total_per_minute=_env_int("CUDA_DB_DEMO_TOTAL_PER_MINUTE", 60),
            demo_client_header=_env_str("CUDA_DB_DEMO_CLIENT_HEADER", ""),
        )
