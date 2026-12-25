"""Geometry settings, and how the server adopts a model's own shapes.

Uses a fake runtime in place of a model, so it runs without a GPU; the same
behaviour against real ONNX files is in test_onnx_model.py.
"""

from __future__ import annotations

import numpy as np
import pytest

import cuda_db.server.app as app_module
from cuda_db import InferenceError, InferenceRuntime, RuntimeConfig
from cuda_db.config import RuntimeSettings


def test_stub_keeps_default_geometry():
    settings = RuntimeSettings()
    assert (settings.input_elems, settings.output_elems) == (3 * 224 * 224, 1000)


def test_model_geometry_is_left_for_the_model_to_answer():
    settings = RuntimeSettings(model_path="model.onnx")
    assert (settings.input_elems, settings.output_elems, settings.input_shape) == (None,) * 3


def test_input_shape_sets_and_checks_element_count():
    assert RuntimeSettings(input_shape=(3, 384, 512)).input_elems == 3 * 384 * 512
    with pytest.raises(ValueError, match="does not match input_shape"):
        RuntimeSettings(input_shape=(3, 8, 8), input_elems=100)
    for bad in ((), (3, 0, 8), (3, -1, 8)):
        with pytest.raises(ValueError, match="positive"):
            RuntimeSettings(input_shape=bad)


def test_geometry_from_environment(monkeypatch):
    for name in ("INPUT_ELEMS", "OUTPUT_ELEMS", "INPUT_SHAPE"):
        monkeypatch.setenv(f"CUDA_DB_{name}", "")
    monkeypatch.setenv("CUDA_DB_MODEL_PATH", "model.onnx")
    assert RuntimeSettings.from_env().input_elems is None
    monkeypatch.setenv("CUDA_DB_INPUT_SHAPE", "3, 384, 512")
    assert RuntimeSettings.from_env().input_shape == (3, 384, 512)
    monkeypatch.setenv("CUDA_DB_INPUT_SHAPE", "3x384x512")
    with pytest.raises(ValueError, match="comma-separated"):
        RuntimeSettings.from_env()
    monkeypatch.setenv("CUDA_DB_INPUT_SHAPE", "")
    monkeypatch.setenv("CUDA_DB_OUTPUT_ELEMS", "0")
    with pytest.raises(ValueError, match="output_elems must be >= 1"):
        RuntimeSettings.from_env()


def test_native_runtime_requires_geometry_without_a_model():
    with pytest.raises(InferenceError, match="required without a model"):
        InferenceRuntime(RuntimeConfig())


@pytest.fixture
def model_runtime(monkeypatch):
    """Stands in for a loaded 2x3x4 model with five classes."""
    seen = []

    class ModelRuntime:
        input_shape = [2, 3, 4]
        input_elems = 24
        output_elems = 5

        def __init__(self, config):
            seen.append((list(config.input_shape), config.input_elems, config.output_elems))

        def stats(self):
            return {"engine": "onnx"}

        def predict(self, array):
            assert array.size == 24
            return 1, np.zeros(5, dtype=np.float32)

        def reset_stats(self):
            pass

        def shutdown(self):
            pass

    monkeypatch.setattr(app_module, "InferenceRuntime", ModelRuntime)
    return seen


async def test_server_validates_requests_against_the_model(client_for, model_runtime):
    async with client_for(RuntimeSettings(model_path="model.onnx")) as client:
        assert model_runtime == [([], 0, 0)]
        config = (await client.get("/healthz")).json()["effective_config"]
        assert config["input_shape"] == [2, 3, 4]
        assert (config["input_elems"], config["output_elems"]) == (24, 5)

        assert (await client.post("/predict", json={"input": [0.0] * 24})).status_code == 200
        assert (await client.post("/predict/raw", content=bytes(96))).status_code == 200
        rejected = await client.post("/predict", json={"input": [0.0] * 23})
        assert rejected.status_code == 400
        assert "expected 24" in rejected.json()["detail"]


async def test_startup_fails_when_one_image_exceeds_the_body_limit(client_for, model_runtime):
    settings = RuntimeSettings(model_path="model.onnx", max_request_bytes=95)
    with pytest.raises(RuntimeError, match="96 bytes but max_request_bytes is 95"):
        async with client_for(settings):
            pass
