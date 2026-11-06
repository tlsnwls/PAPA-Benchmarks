"""Wire contracts for internal and public APIs."""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator


class LogitsRequest(BaseModel):
    request_id: str = Field(min_length=1, max_length=128)
    logits: list[float]
    preprocess_ms: float = Field(ge=0)
    inference_ms: float = Field(ge=0)
    inference_pod: str

    @field_validator("logits")
    @classmethod
    def validate_logits_length(cls, value: list[float]) -> list[float]:
        if len(value) != 1000:
            raise ValueError("ResNet-50 output must contain exactly 1000 logits")
        return value


class ClassScore(BaseModel):
    index: int = Field(ge=0, lt=1000)
    label: str
    score: float = Field(ge=0, le=1)


class ChainTimings(BaseModel):
    preprocess_ms: float = Field(ge=0)
    inference_ms: float = Field(ge=0)
    postprocess_ms: float = Field(ge=0)
    inference_service_ms: float = Field(ge=0)
    gateway_ms: float = Field(default=0, ge=0)


class ChainPods(BaseModel):
    gateway: str = ""
    inference: str
    postprocessor: str


class ClassificationResponse(BaseModel):
    schema_version: int = 1
    request_id: str
    model: str
    weights: str
    top_k: list[ClassScore]
    timings: ChainTimings
    pods: ChainPods


class ServiceInfo(BaseModel):
    service: str
    version: str
    ready: bool

