"""The public demo: the one inference route without a key, so its limits matter."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("PIL", reason="Pillow is needed to decode images")

from cuda_db.config import RuntimeSettings
from cuda_db.security.keys import generate_key
from cuda_db.server.demo import MAX_DEMO_BYTES, DemoRateLimiter

from .images import encode, plain

URL = "/demo/predict"
ORIGIN = "https://demo.example"
HEADERS = {"origin": ORIGIN}
PHOTO = encode([[[1, 2, 3], [4, 5, 6]]])


@pytest.fixture
def demo_settings(tmp_path):
    def make(**options) -> RuntimeSettings:
        manifest = tmp_path / "model.manifest.json"
        manifest.write_text(json.dumps({
            "preprocessing": plain([1, 2]),
            "classification": {"activation": "softmax", "labels": list("abcdef")},
        }))
        keys = tmp_path / "keys.json"
        if not keys.exists():
            generate_key("test", keys)
        return RuntimeSettings(**{
            "input_shape": (3, 1, 2), "output_elems": 6, "model_manifest": str(manifest),
            "demo_origins": (ORIGIN,), "deployment_mode": True, "api_keys_file": str(keys),
            **options,
        })

    return make


async def test_demo_predicts_without_a_key_and_hides_raw_scores(client_for, demo_settings):
    async with client_for(demo_settings()) as client:
        response = await client.post(URL, content=PHOTO, headers=HEADERS)
        assert response.status_code == 200
        assert set(response.json()) == {"predictions", "latency_ms"}
        assert response.json()["predictions"][0]["label"] == "f"
        assert response.headers["access-control-allow-origin"] == ORIGIN
        assert (await client.get("/demo/status", headers=HEADERS)).json() == {"status": "ready"}
        # Turning the demo on must not open the real API.
        assert (await client.post("/predict/image", content=PHOTO, headers=HEADERS)).status_code == 401


async def test_demo_is_off_by_default(client_for, demo_settings):
    async with client_for(demo_settings(demo_origins=())) as client:
        for request in (client.post(URL, content=PHOTO, headers=HEADERS),
                        client.get("/demo/status", headers=HEADERS)):
            assert (await request).status_code == 404


@pytest.mark.parametrize("headers", [{}, {"origin": "https://evil.example"}, {"origin": "null"}])
async def test_other_origins_are_refused(client_for, demo_settings, headers):
    async with client_for(demo_settings()) as client:
        response = await client.post(URL, content=PHOTO, headers=headers)
    assert response.status_code == 403
    assert "access-control-allow-origin" not in response.headers


async def test_browser_preflight(client_for, demo_settings):
    async with client_for(demo_settings()) as client:
        response = await client.options(URL, headers=HEADERS)
        assert response.status_code == 204
        assert response.headers["access-control-allow-methods"] == "POST"
        assert response.headers["access-control-allow-headers"] == "content-type"
        assert (await client.put(URL, headers=HEADERS)).status_code == 405


async def test_visitor_limit_uses_the_proxy_header_and_is_readable_by_the_page(
    client_for, demo_settings
):
    settings = demo_settings(demo_visitor_per_minute=2, demo_client_header="X-Demo-Client")
    async with client_for(settings) as client:
        async def send(address):
            return await client.post(
                URL, content=PHOTO, headers={**HEADERS, "X-Demo-Client": address}
            )

        assert [(await send("192.0.2.1")).status_code for _ in range(3)] == [200, 200, 429]
        limited = await send("192.0.2.1")
        assert 1 <= int(limited.headers["retry-after"]) <= 60
        assert limited.headers["access-control-allow-origin"] == ORIGIN
        assert "retry-after" in limited.headers["access-control-expose-headers"]
        assert (await send("192.0.2.2")).status_code == 200
        # Addresses in one IPv6 /64 are one visitor.
        assert [(await send(f"2001:db8::{n}")).status_code for n in (1, 2, 3)] == [200, 200, 429]
        # A missing or malformed address must not be a way around the limit.
        assert [(await send(a)).status_code for a in ("", "x", "y")] == [200, 200, 429]


async def test_oversized_and_invalid_photos_are_refused(client_for, demo_settings):
    async with client_for(demo_settings()) as client:
        big = await client.post(URL, content=bytes(MAX_DEMO_BYTES + 1), headers=HEADERS)
        assert big.status_code == 413
        bad = await client.post(URL, content=b"not a photo", headers=HEADERS)
        assert bad.status_code == 415
        assert bad.headers["access-control-allow-origin"] == ORIGIN


async def test_demo_without_labels_fails_at_startup(client_for, demo_settings):
    with pytest.raises(RuntimeError, match="demo needs"):
        async with client_for(demo_settings(model_manifest="")):
            pass


@pytest.mark.parametrize("origin", ["*", "https://a.example/", "http://a.example", "a.example"])
def test_unsafe_origins_are_rejected(origin):
    with pytest.raises(ValueError, match="demo origin"):
        RuntimeSettings(demo_origins=(origin,))


def test_limiter_slides_and_bounds_everyone_together():
    now = [0.0]
    limiter = DemoRateLimiter(per_visitor=2, total=3, clock=lambda: now[0])
    assert limiter.retry_after("a") == 0
    now[0] = 10.0
    assert limiter.retry_after("a") == 0
    assert limiter.retry_after("a") == 50
    assert limiter.retry_after("b") == 0
    assert limiter.retry_after("c") == 50  # The total is used up.
    now[0] = 60.0
    assert limiter.retry_after("c") == 0
    assert len(limiter._accepted) == 3
