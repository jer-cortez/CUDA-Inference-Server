"""End-to-end tests for POST /predict/image.

The stub engine echoes its input, so responses show exactly which tensor the
server produced from the upload.
"""

from __future__ import annotations

import asyncio
import json
import threading

import numpy as np
import pytest

pytest.importorskip("PIL", reason="Pillow is needed to decode images")

from cuda_db.config import RuntimeSettings
from cuda_db.server.admission import PREDICTION_PATHS
from cuda_db.server.routes import router

from .images import encode, plain, png_claiming

URL = "/predict/image"
SHAPE = (3, 1, 2)


@pytest.fixture
def image_settings(tmp_path):
    def make(preprocessing=None, manifest=None, **options) -> RuntimeSettings:
        path = tmp_path / "model.manifest.json"
        content = {"preprocessing": preprocessing or plain([1, 2])} if manifest is None else manifest
        path.write_text(json.dumps(content))
        return RuntimeSettings(**{
            "input_shape": SHAPE, "output_elems": 6, "model_manifest": str(path), **options
        })

    return make


async def test_png_and_jpeg_reach_the_engine(client_for, image_settings):
    async with client_for(image_settings()) as client:
        response = await client.post(URL, content=encode([[[1, 2, 3], [4, 5, 6]]]))
        assert response.status_code == 200
        assert response.json()["output"] == [1, 4, 2, 5, 3, 6]

        gray = encode(np.full((8, 16, 3), 100), "JPEG")
        response = await client.post(URL, content=gray)
        np.testing.assert_allclose(response.json()["output"], [100] * 6, atol=2)
        assert (await client.get("/healthz")).json()["image_uploads"] is True


async def test_concurrent_uploads_keep_their_own_results(client_for, image_settings):
    async with client_for(image_settings(max_wait_ms=20)) as client:
        responses = await asyncio.gather(
            *(client.post(URL, content=encode(np.full((1, 2, 3), n))) for n in range(8))
        )
    assert [r.json()["output"] for r in responses] == [[n] * 6 for n in range(8)]


@pytest.mark.parametrize(
    "body,status",
    [
        (b"", 415),
        (b"secret-marker", 415),
        (encode(np.zeros((64, 64, 3)))[:60], 400),
        (png_claiming(6_000, 6_000), 413),
        (bytes(5_000), 413),
    ],
)
async def test_bad_uploads_are_client_errors_and_server_stays_ready(
    client_for, image_settings, body, status
):
    settings = image_settings(max_request_bytes=4_096, max_inflight_requests=1)
    async with client_for(settings) as client:
        # More than the admission capacity: a leaked slot would show as 503.
        for _ in range(3):
            response = await client.post(URL, content=body)
            assert response.status_code == status
            assert "secret-marker" not in response.text
        assert (await client.get("/readyz")).status_code == 200
        good = await client.post(URL, content=encode(np.zeros((1, 2, 3))))
        assert good.status_code == 200


async def test_without_preprocessing_settings_the_endpoint_is_off(client_for, image_settings):
    for settings in (
        RuntimeSettings(input_elems=6, output_elems=6),
        image_settings(manifest={"model_version": "v1"}),
    ):
        async with client_for(settings) as client:
            assert (await client.post(URL, content=b"x")).status_code == 501
            assert (await client.get("/healthz")).json()["image_uploads"] is False


@pytest.mark.parametrize(
    "options,message",
    [
        ({"preprocessing": plain([2, 1])}, "the model expects"),
        ({"input_shape": None, "input_elems": 7}, "7 values"),
        ({"preprocessing": {"layout": "NCHW"}}, "scale"),
        ({"manifest": []}, "JSON object"),
    ],
)
async def test_mismatched_manifest_fails_at_startup(client_for, image_settings, options, message):
    with pytest.raises(ValueError, match=message):
        async with client_for(image_settings(**options)):
            pass


def test_manifest_for_another_model_is_rejected(image_settings):
    from cuda_db.server.app import _load_manifest

    settings = image_settings(manifest={"sha256": "a" * 64})
    assert _load_manifest(settings, "a" * 64) == {"sha256": "a" * 64}
    with pytest.raises(ValueError, match="different model file"):
        _load_manifest(settings, "b" * 64)


async def test_timed_out_upload_never_reaches_the_gpu(client_for, image_settings, monkeypatch):
    import cuda_db.preprocessing.image_utils as image_utils

    release = threading.Event()

    def slow_decode(self, data):
        release.wait(5)
        return np.zeros((1, 2, 3), dtype=np.uint8)

    monkeypatch.setattr(image_utils.ImagePreprocessor, "decode", slow_decode)
    async with client_for(image_settings(request_timeout_ms=100)) as client:
        try:
            assert (await client.post(URL, content=b"x")).status_code == 504
            # The abandoned decode still holds its slot until it finishes.
            assert (await client.get("/healthz")).json()["admission_inflight"] == 1
        finally:
            release.set()
        for _ in range(100):
            health = (await client.get("/healthz")).json()
            if health["admission_inflight"] == 0:
                break
            await asyncio.sleep(0.01)
        assert (health["admission_inflight"], health["total_requests"]) == (0, 0)


def test_every_post_route_is_signed_in_and_bounded():
    posts = {route.path for route in router.routes if "POST" in route.methods}
    assert posts == set(PREDICTION_PATHS.values())
