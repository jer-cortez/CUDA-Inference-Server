"""HTTP surface: three prediction endpoints plus health and readiness.

/predict takes JSON and is the friendly default. /predict/raw takes the same
tensor as binary float32 and exists because JSON cannot carry a ResNet input
cheaply: 150,528 floats encode to ~3.1 MB of text costing ~90 ms to serialize
and parse, against single-digit-millisecond inference. Benchmarking through
JSON would measure Python's JSON parser and, because that cost is paid per
request regardless of batching, would understate the batching win.

/predict/image takes a JPEG or PNG file and prepares it on the server, using
the settings in the model's manifest. All three share one execution path below
so they cannot drift apart.
"""

from __future__ import annotations

import asyncio
import logging
import time
from concurrent.futures import Future
from typing import Any, Callable

import numpy as np
from fastapi import APIRouter, HTTPException, Request

from ..preprocessing.image_utils import ImageError
from ..schemas.prediction import DemoResponse, PredictionRequest, PredictionResponse
from .admission import DEMO_PATH
from .demo import DEMO_STATUS_PATH
from .observability import log_message

router = APIRouter()
# Included only when the demo is enabled; see demo.py for its limits.
demo_router = APIRouter()
logger = logging.getLogger("cuda_db.inference")

# Little-endian float32. Explicit rather than "f4" so the wire format is fixed
# by the protocol instead of by whatever the server's native byte order is.
RAW_DTYPE = "<f4"
RAW_ITEMSIZE = 4


def _finish_native_future(future: asyncio.Future, request: Request) -> None:
    """Observe detached failures and make an unhealthy engine unready."""
    try:
        exception = future.exception()
    except (asyncio.CancelledError, Exception):
        return
    if isinstance(exception, request.app.state.inference_error_type):
        request.app.state.ready = False
        request.app.state.readiness_detail = f"inference engine failed: {exception}"
        request.app.state.admission.close()
        logger.error(
            log_message(
                "late_inference_engine_failure",
                failure_type=type(exception).__name__,
                request_id=request.scope.get("cuda_db.request_id", "-"),
            ),
            extra={
                "failure_type": type(exception).__name__,
                "request_id": request.scope.get("cuda_db.request_id", "-"),
            },
        )


async def _predict(array: np.ndarray, request: Request) -> PredictionResponse:
    """Run one tensor that already has the right length."""
    if not np.isfinite(array).all():
        raise HTTPException(status_code=400, detail="input values must all be finite")
    return await _run(lambda: request.app.state.runtime.predict(array), request)


async def _run(
    work_fn: Callable[[], tuple[int, Any]], request: Request
) -> PredictionResponse:
    """Run blocking work ending in predict() and wait for its result.

    The native predict() blocks while the scheduler batches and runs, so it
    must not run on the event loop -- otherwise concurrent requests would
    serialize and never form a batch, which is the whole point of the system.
    """
    deadline = request.scope["cuda_db.deadline"]
    if time.monotonic() >= deadline:
        raise HTTPException(status_code=504, detail="inference deadline exceeded")

    started = time.perf_counter()
    work: Future = request.app.state.executor.submit(work_fn)
    request.scope["cuda_db.admission_lease"].attach_work(work)
    wrapped = asyncio.wrap_future(work)
    wrapped.add_done_callback(lambda future: _finish_native_future(future, request))
    request_id, output = await asyncio.shield(wrapped)
    latency_ms = (time.perf_counter() - started) * 1000.0

    labels = request.app.state.class_labels
    return PredictionResponse(
        request_id=request_id,
        predictions=None if labels is None else labels.top(output),
        output=output.tolist(),
        latency_ms=latency_ms,
    )


@router.post("/predict", response_model=PredictionResponse, response_model_exclude_none=True)
async def predict(body: PredictionRequest, request: Request) -> PredictionResponse:
    settings = request.app.state.settings
    if len(body.input) != settings.input_elems:
        raise HTTPException(
            status_code=400,
            detail=f"expected {settings.input_elems} input elements, got {len(body.input)}",
        )

    return await _predict(np.asarray(body.input, dtype=np.float32), request)


@router.post("/predict/raw", response_model=PredictionResponse, response_model_exclude_none=True)
async def predict_raw(request: Request) -> PredictionResponse:
    """Binary tensor input: the body is input_elems little-endian float32 values.

    The response stays JSON -- even 1000 output floats is ~12 KB, small enough
    not to matter, and it keeps the response readable.
    """
    settings = request.app.state.settings
    body = await request.body()

    expected_bytes = settings.input_elems * RAW_ITEMSIZE
    if len(body) != expected_bytes:
        raise HTTPException(
            status_code=400,
            detail=(
                f"expected {expected_bytes} bytes "
                f"({settings.input_elems} float32 values), got {len(body)}"
            ),
        )

    # A view over the request body, not a copy -- which is the entire point of
    # this endpoint existing.
    array = np.frombuffer(body, dtype=RAW_DTYPE)
    return await _predict(array, request)


@router.post("/predict/image", response_model=PredictionResponse, response_model_exclude_none=True)
async def predict_image(request: Request) -> PredictionResponse:
    """JPEG or PNG input: the body is the file itself, not a form upload.

    Decoding takes milliseconds of CPU, so it runs on the same executor thread
    as the prediction, under the same admission slot, and off the event loop.
    latency_ms therefore includes it.
    """
    state = request.app.state
    preprocessor = state.image_preprocessor
    if preprocessor is None:
        raise HTTPException(
            status_code=501, detail="this model has no image preprocessing settings"
        )
    body = await request.body()
    deadline = request.scope["cuda_db.deadline"]

    def decode_and_predict() -> tuple[int, Any]:
        array = preprocessor(body)
        # Do not spend GPU time on a caller who has already been timed out.
        if time.monotonic() >= deadline:
            raise HTTPException(status_code=504, detail="inference deadline exceeded")
        return state.runtime.predict(array)

    try:
        return await _run(decode_and_predict, request)
    except ImageError as exc:
        raise HTTPException(status_code=exc.status, detail=str(exc)) from None


@demo_router.post(DEMO_PATH, response_model=DemoResponse)
async def demo_predict(request: Request) -> DemoResponse:
    """The same prediction as /predict/image, without the raw scores."""
    result = await predict_image(request)
    return DemoResponse(predictions=result.predictions, latency_ms=result.latency_ms)


@demo_router.get(DEMO_STATUS_PATH)
async def demo_status(request: Request) -> dict:
    """Lets the page tell "switched off" from "ready" before anyone uploads."""
    return await readyz(request)


@router.get("/healthz")
async def healthz(request: Request) -> dict:
    runtime = getattr(request.app.state, "runtime", None)
    if runtime is None:
        raise HTTPException(status_code=503, detail="server is not ready")
    settings = request.app.state.settings
    # This route remains private in the deployment proxy. Use an explicit
    # allowlist: serializing all settings would expose credential/model paths.
    effective_config = {
        name: getattr(settings, name)
        for name in (
            "max_batch_size", "max_wait_ms", "input_elems", "output_elems",
            "input_shape",
            "executor_workers", "request_timeout_ms", "max_inflight_requests",
            "max_request_bytes", "max_image_pixels", "require_gpu",
            "auth_required", "deployment_mode",
        )
    }
    return {
        "status": "ok", **runtime.stats(),
        "process_id": request.app.state.process_id,
        "model_sha256": request.app.state.model_sha256,
        "image_uploads": request.app.state.image_preprocessor is not None,
        "class_labels": request.app.state.class_labels is not None,
        "admission_inflight": request.app.state.admission.inflight,
        "effective_config": effective_config,
    }


@router.get("/readyz")
async def readyz(request: Request) -> dict:
    if not request.app.state.ready:
        raise HTTPException(status_code=503, detail="server is not ready")
    return {"status": "ready"}
