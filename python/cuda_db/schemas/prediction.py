"""Request/response bodies for the prediction endpoint.

The JSON request is a flat float vector. Raw tensors and encoded images are sent
as the request body itself, so they have no schema here.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    input: list[float] = Field(
        ...,
        description="Flattened input tensor, input_elems floats long.",
    )


class ClassPrediction(BaseModel):
    label: str
    percent: float = Field(..., description="Probability from 0 to 100.")
    class_index: int = Field(..., description="Position of this class in output.")


class PredictionResponse(BaseModel):
    request_id: int = Field(..., description="Scheduler-assigned id for this request.")
    predictions: list[ClassPrediction] | None = Field(
        None,
        description="Most likely classes, best first. Omitted if the model has no labels.",
    )
    output: list[float] = Field(..., description="Flattened output tensor.")
    latency_ms: float = Field(..., description="Server-side time from submission to result, including image decoding.")


class DemoResponse(BaseModel):
    predictions: list[ClassPrediction]
    latency_ms: float
