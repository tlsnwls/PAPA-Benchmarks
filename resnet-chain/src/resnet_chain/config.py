"""Environment-backed configuration shared by the three services."""

from __future__ import annotations

import os
from dataclasses import dataclass


def _positive_int(name: str, default: int) -> int:
    raw = os.getenv(name, str(default))
    try:
        value = int(raw)
    except ValueError as exc:
        raise RuntimeError(f"{name} must be an integer") from exc
    if value <= 0:
        raise RuntimeError(f"{name} must be positive")
    return value


def _positive_float(name: str, default: float) -> float:
    raw = os.getenv(name, str(default))
    try:
        value = float(raw)
    except ValueError as exc:
        raise RuntimeError(f"{name} must be a number") from exc
    if value <= 0:
        raise RuntimeError(f"{name} must be positive")
    return value

def _nonnegative_int(name: str, default: int) -> int:
    raw = os.getenv(name, str(default))
    try:
        value = int(raw)
    except ValueError as exc:
        raise RuntimeError(f"{name} must be an integer") from exc
    if value < 0:
        raise RuntimeError(f"{name} must be non-negative")
    return value 

@dataclass(frozen=True)
class CommonSettings:
    service_name: str
    max_image_bytes: int
    pod_name: str

    @classmethod
    def load(cls, default_service_name: str) -> "CommonSettings":
        return cls(
            service_name=os.getenv("SERVICE_NAME", default_service_name),
            max_image_bytes=_positive_int("MAX_IMAGE_BYTES", 2 * 1024 * 1024),
            pod_name=os.getenv("POD_NAME", os.getenv("HOSTNAME", "unknown")),
        )


@dataclass(frozen=True)
class GatewaySettings:
    common: CommonSettings
    inference_url: str
    downstream_timeout_seconds: float
    downstream_max_connections: int
    downstream_max_keepalive_connections: int

    @classmethod
    def load(cls) -> "GatewaySettings":
        return cls(
            common=CommonSettings.load("resnet-gateway"),
            inference_url=os.getenv(
                "INFERENCE_URL", "http://resnet-inference:8080"
            ).rstrip("/"),
            downstream_timeout_seconds=_positive_float(
                "DOWNSTREAM_TIMEOUT_SECONDS", 20.0
            ),
            downstream_max_connections=_positive_int(
                "GATEWAY_DOWNSTREAM_MAX_CONNECTIONS", 256
            ),
            downstream_max_keepalive_connections=_nonnegative_int(
                "GATEWAY_DOWNSTREAM_MAX_KEEPALIVE_CONNECTIONS", 0
            ),
        )


@dataclass(frozen=True)
class InferenceSettings:
    common: CommonSettings
    model_path: str
    model_metadata_path: str
    postprocessor_url: str
    downstream_timeout_seconds: float
    max_inflight: int
    intra_op_threads: int
    inter_op_threads: int

    @classmethod
    def load(cls) -> "InferenceSettings":
        return cls(
            common=CommonSettings.load("resnet-inference"),
            model_path=os.getenv("MODEL_PATH", "/opt/model/resnet50.onnx"),
            model_metadata_path=os.getenv(
                "MODEL_METADATA_PATH", "/opt/model/model-metadata.json"
            ),
            postprocessor_url=os.getenv(
                "POSTPROCESSOR_URL", "http://resnet-postprocessor:8080"
            ).rstrip("/"),
            downstream_timeout_seconds=_positive_float(
                "DOWNSTREAM_TIMEOUT_SECONDS", 20.0
            ),
            max_inflight=_positive_int("MAX_INFLIGHT", 4),
            intra_op_threads=_positive_int("ORT_INTRA_OP_THREADS", 1),
            inter_op_threads=_positive_int("ORT_INTER_OP_THREADS", 1),
        )


@dataclass(frozen=True)
class PostprocessorSettings:
    common: CommonSettings
    labels_path: str
    top_k: int

    @classmethod
    def load(cls) -> "PostprocessorSettings":
        return cls(
            common=CommonSettings.load("resnet-postprocessor"),
            labels_path=os.getenv("LABELS_PATH", "/opt/model/labels.json"),
            top_k=_positive_int("TOP_K", 5),
        )

