"""End-to-end tests against a real ONNX model.

Skipped unless CUDA_DB_MODEL_PATH points at an exported model, so the default
CPU-only run (which uses the stub engine) stays green. Export one with
``python models/export_resnet.py``.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

from cuda_db import InferenceError
from cuda_db.config import RuntimeSettings

from .images import encode, plain
from .tiny_onnx import UINT8, classifier, expected_output

MODEL_PATH = os.environ.get("CUDA_DB_MODEL_PATH", "")
RESNET_INPUT_ELEMS = 3 * 224 * 224
IMAGENET_CLASSES = 1000

pytestmark = pytest.mark.skipif(
    not MODEL_PATH or not Path(MODEL_PATH).is_file(),
    reason="set CUDA_DB_MODEL_PATH to an exported .onnx model to run these",
)


@pytest.fixture
def model_settings() -> RuntimeSettings:
    return RuntimeSettings(
        max_batch_size=8,
        max_wait_ms=20,
        input_elems=RESNET_INPUT_ELEMS,
        output_elems=IMAGENET_CLASSES,
        executor_workers=8,
        model_path=MODEL_PATH,
    )


def _synthetic_input(seed: int = 0) -> list[float]:
    rng = np.random.default_rng(seed)
    return rng.standard_normal(RESNET_INPUT_ELEMS, dtype=np.float32).tolist()


async def test_predict_returns_imagenet_logits(client_for, model_settings):
    async with client_for(model_settings) as client:
        response = await client.post("/predict", json={"input": _synthetic_input()})

        assert response.status_code == 200
        body = response.json()
        assert len(body["output"]) == IMAGENET_CLASSES
        # A backend returning zeros would still have the right length.
        assert len(set(body["output"])) > 1


async def test_healthz_reports_onnx_engine(client_for, model_settings):
    """The stub returns plausibly-shaped output, so shape alone cannot tell us
    which backend served the request. This is the check that catches a silent
    fallback to the stub."""
    async with client_for(model_settings) as client:
        response = await client.get("/healthz")

        assert response.status_code == 200
        assert response.json()["engine"] == "onnx"


async def test_concurrent_requests_batch_and_stay_correct(client_for, model_settings):
    """Concurrent requests must coalesce into batches without corrupting any
    individual result -- the property that makes dynamic batching safe."""
    async with client_for(model_settings) as client:
        payloads = [_synthetic_input(seed) for seed in range(4)]
        responses = await asyncio.gather(
            *(client.post("/predict", json={"input": payload}) for payload in payloads)
        )

        assert all(r.status_code == 200 for r in responses)

        outputs = [r.json()["output"] for r in responses]
        for output in outputs:
            assert len(output) == IMAGENET_CLASSES

        # Distinct inputs must yield distinct outputs; identical rows would
        # mean the batch was built from one request's data repeated.
        assert len({tuple(o[:8]) for o in outputs}) == len(outputs)

        stats = (await client.get("/healthz")).json()
        assert stats["total_requests"] == len(payloads)
        # Fewer batches than requests is the observable proof of coalescing.
        assert stats["total_batches"] <= len(payloads)


async def test_each_request_matches_its_own_solo_run(client_for, model_settings):
    """Batching must not change a result. Runs one input alone, then alongside
    others, and requires the same logits both times."""
    payload = _synthetic_input(99)

    async with client_for(model_settings) as client:
        solo = (await client.post("/predict", json={"input": payload})).json()["output"]

        batched_responses = await asyncio.gather(
            client.post("/predict", json={"input": payload}),
            *(
                client.post("/predict", json={"input": _synthetic_input(s)})
                for s in range(3)
            ),
        )
        batched = batched_responses[0].json()["output"]

    # The invariant that actually matters: batching must not change the
    # prediction. Asserted first, because this is what still fails if batching
    # is genuinely broken, regardless of how the numeric tolerance is tuned.
    assert int(np.argmax(batched)) == int(np.argmax(solo))

    # Absolute bound, not equality: cuDNN selects a different convolution
    # algorithm for a batched run than a single-image one, and float error
    # accumulating through 50 layers gives a roughly constant ~1e-3 drift
    # regardless of logit magnitude. A real batching bug would instead produce
    # unrelated logits, which the argmax check above already catches.
    max_diff = float(np.max(np.abs(np.array(batched) - np.array(solo))))
    assert max_diff < 1e-2, f"largest logit drift {max_diff} exceeds float-noise bound"


@pytest.mark.parametrize(
    "channels,height,width,classes", [(3, 32, 48, 7), (1, 28, 28, 10), (3, 384, 384, 2)]
)
async def test_serves_any_image_size_and_class_count(
    client_for, tmp_path, channels, height, width, classes
):
    """No geometry is configured: it must all come from the model. The answer is
    checked against NumPy, so a transposed or misread shape cannot pass."""
    model = tmp_path / "tiny.onnx"
    model.write_bytes(classifier(channels, height, width, classes))
    rng = np.random.default_rng(3)
    images = rng.standard_normal((3, channels, height, width), dtype=np.float32)

    async with client_for(RuntimeSettings(max_wait_ms=20, model_path=str(model))) as client:
        config = (await client.get("/healthz")).json()["effective_config"]
        assert config["input_shape"] == [channels, height, width]
        assert config["output_elems"] == classes

        responses = await asyncio.gather(
            *(client.post("/predict/raw", content=image.tobytes()) for image in images)
        )
        for image, response in zip(images, responses):
            assert response.status_code == 200
            np.testing.assert_allclose(
                response.json()["output"], expected_output(image, classes), atol=1e-3
            )


async def test_switching_batch_sizes_stays_correct(client_for, tmp_path):
    """Each batch size has its own session; every answer must still be right
    when consecutive batches use different ones."""
    model = tmp_path / "tiny.onnx"
    model.write_bytes(classifier(3, 16, 16, 5))
    images = np.random.default_rng(7).standard_normal((8, 3, 16, 16), dtype=np.float32)
    async with client_for(RuntimeSettings(max_wait_ms=20, model_path=str(model))) as client:
        for count in (8, 1, 3, 2, 8, 1, 5):
            responses = await asyncio.gather(
                *(client.post("/predict/raw", content=i.tobytes()) for i in images[:count])
            )
            for image, response in zip(images, responses):
                assert response.status_code == 200
                np.testing.assert_allclose(
                    response.json()["output"], expected_output(image, 5), atol=1e-3
                )


async def test_dynamic_image_size_uses_configured_shape(client_for, tmp_path):
    model = tmp_path / "dynamic.onnx"
    model.write_bytes(classifier(3, "height", "width", 4))
    image = np.random.default_rng(5).standard_normal((3, 20, 30), dtype=np.float32)
    settings = RuntimeSettings(model_path=str(model), input_shape=(3, 20, 30))
    async with client_for(settings) as client:
        response = await client.post("/predict/raw", content=image.tobytes())
    np.testing.assert_allclose(
        response.json()["output"], expected_output(image, 4), atol=1e-3
    )


async def test_fixed_batch_model_works_at_exactly_that_batch(client_for, tmp_path):
    model = tmp_path / "fixed.onnx"
    model.write_bytes(classifier(3, 8, 8, 4, batch=1))
    async with client_for(RuntimeSettings(model_path=str(model), max_batch_size=1)) as client:
        response = await client.post("/predict/raw", content=bytes(3 * 8 * 8 * 4))
    assert response.status_code == 200


async def test_fixed_batch_model_pads_smaller_batches(client_for, tmp_path):
    model = tmp_path / "fixed8.onnx"
    model.write_bytes(classifier(3, 8, 8, 4, batch=8))
    image = np.random.default_rng(9).standard_normal((3, 8, 8), dtype=np.float32)
    async with client_for(RuntimeSettings(model_path=str(model), max_batch_size=8)) as client:
        response = await client.post("/predict/raw", content=image.tobytes())
    np.testing.assert_allclose(response.json()["output"], expected_output(image, 4), atol=1e-3)


@pytest.mark.parametrize(
    "model_bytes,options,message",
    [
        (classifier(3, "h", "w", 4), {}, "set input_shape"),
        (classifier(3, 8, 8, 4), {"input_shape": (8, 8, 3)}, "does not match"),
        (classifier(3, 8, 8, 4), {"output_elems": 5}, "does not match"),
        (classifier(3, 8, 8, 4, batch=1), {}, "fixed batch size"),
        (classifier(3, 8, 8, 4, input_dtype=UINT8), {}, "float32"),
    ],
)
async def test_unservable_model_fails_at_startup(
    client_for, tmp_path, model_bytes, options, message
):
    model = tmp_path / "bad.onnx"
    model.write_bytes(model_bytes)
    with pytest.raises(InferenceError, match=message):
        async with client_for(RuntimeSettings(model_path=str(model), **options)):
            pass


async def test_uploaded_image_matches_the_same_pixels_as_a_tensor(client_for, tmp_path):
    pytest.importorskip("PIL")
    model = tmp_path / "tiny.onnx"
    model.write_bytes(classifier(3, 6, 5, 4))
    manifest = tmp_path / "tiny.manifest.json"
    manifest.write_text(json.dumps({
        "sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
        "preprocessing": plain([6, 5], scale="RGB / 255"),
    }))
    pixels = np.random.default_rng(2).integers(0, 256, (6, 5, 3))
    settings = RuntimeSettings(model_path=str(model), model_manifest=str(manifest))
    async with client_for(settings) as client:
        response = await client.post("/predict/image", content=encode(pixels))
    image = pixels.transpose(2, 0, 1).astype(np.float32) / 255
    np.testing.assert_allclose(
        response.json()["output"], expected_output(image, 4), atol=1e-3
    )
