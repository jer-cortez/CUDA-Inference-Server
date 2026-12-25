"""Class names and percentages. The stub echoes its input as the scores."""

from __future__ import annotations

import json

import numpy as np
import pytest

from cuda_db.config import RuntimeSettings
from cuda_db.labels import ClassLabels

NAMES = ["cat", "dog", "bird", "fish", "frog", "horse"]


def labels(activation="softmax", names=NAMES):
    return ClassLabels.from_manifest(
        {"activation": activation, "labels": names}, len(names)
    )


def test_softmax_percentages_are_ranked_and_correct():
    top = labels().top(np.log([0.05, 0.6, 0.2, 0.1, 0.03, 0.02]))
    assert [(p["label"], p["percent"], p["class_index"]) for p in top] == [
        ("dog", 60.0, 1), ("bird", 20.0, 2), ("fish", 10.0, 3), ("cat", 5.0, 0), ("frog", 3.0, 4)
    ]


def test_sigmoid_scores_each_class_independently():
    top = labels("sigmoid", ["indoor", "night"]).top(np.array([0.0, 100.0]))
    assert [(p["label"], p["percent"]) for p in top] == [("night", 100.0), ("indoor", 50.0)]


def test_probabilities_are_used_as_they_are():
    top = labels("none", ["cat", "dog"]).top(np.array([0.25, 0.75]))
    assert [(p["label"], p["percent"]) for p in top] == [("dog", 75.0), ("cat", 25.0)]


@pytest.mark.parametrize("activation", ["softmax", "sigmoid"])
@pytest.mark.filterwarnings("error")
def test_extreme_scores_do_not_overflow(activation):
    top = labels(activation).top(np.array([3e38, -3e38, 0, 1, 2, 3], dtype=np.float32))
    assert (top[0]["label"], top[0]["percent"]) == ("cat", 100.0)


def test_ranking_survives_percentages_that_round_to_a_tie():
    top = labels().top(np.array([100, 1, 2, 3, 4, 5], dtype=np.float32))
    assert [p["label"] for p in top] == ["cat", "horse", "frog", "fish", "bird"]


@pytest.mark.parametrize(
    "settings,message",
    [
        ([], "exactly"),
        ({"labels": NAMES}, "exactly"),
        ({"activation": "softmax", "labels": NAMES, "top": 3}, "exactly"),
        ({"activation": "logits", "labels": NAMES}, "activation"),
        ({"activation": "softmax", "labels": "cat"}, "non-empty"),
        ({"activation": "softmax", "labels": [*NAMES[:5], " "]}, "non-empty"),
        ({"activation": "softmax", "labels": NAMES[:5]}, "5 labels but the model has 6"),
    ],
)
def test_rejects_unclear_settings(settings, message):
    with pytest.raises(ValueError, match=message):
        ClassLabels.from_manifest(settings, 6)


def test_raw_scores_declared_as_probabilities_are_caught():
    labels("none").check_probe(np.array([0.0, 1.0]))
    labels("softmax").check_probe(np.array([-4.0, 9.0]))
    for scores in ([-4.0, 0.5], [0.5, 9.0]):
        with pytest.raises(ValueError, match="not probabilities"):
            labels("none").check_probe(np.array(scores))


@pytest.fixture
def settings_for(tmp_path):
    def make(manifest) -> RuntimeSettings:
        path = tmp_path / "manifest.json"
        path.write_text(json.dumps(manifest))
        return RuntimeSettings(input_elems=6, output_elems=6, model_manifest=str(path))

    return make


async def test_endpoints_return_names_and_keep_raw_scores(client_for, settings_for):
    manifest = {"classification": {"activation": "softmax", "labels": NAMES}}
    scores = [0.0, 1.0, 9.0, 2.0, 3.0, 4.0]
    async with client_for(settings_for(manifest)) as client:
        as_json = (await client.post("/predict", json={"input": scores})).json()
        raw = np.array(scores, dtype="<f4").tobytes()
        as_raw = (await client.post("/predict/raw", content=raw)).json()
        assert (await client.get("/healthz")).json()["class_labels"] is True
    assert as_json["predictions"] == as_raw["predictions"]
    assert [p["label"] for p in as_json["predictions"]] == ["bird", "horse", "frog", "fish", "dog"]
    assert as_json["predictions"][0]["percent"] == pytest.approx(99.0, abs=0.5)
    assert as_json["output"] == scores


async def test_response_is_unchanged_without_labels(client_for, settings_for):
    async with client_for(settings_for({})) as client:
        body = (await client.post("/predict", json={"input": [0.0] * 6})).json()
    assert set(body) == {"request_id", "output", "latency_ms"}


async def test_wrong_label_count_fails_at_startup(client_for, settings_for):
    manifest = {"classification": {"activation": "softmax", "labels": NAMES[:2]}}
    with pytest.raises(ValueError, match="2 labels"):
        async with client_for(settings_for(manifest)):
            pass
