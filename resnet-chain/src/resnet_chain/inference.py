"""CPU-only ResNet-50 inference service and PAPA scaling target."""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException, Request

from . import __version__
from .config import InferenceSettings
from .image_processing import InvalidImage, preprocess_image
from .schemas import ClassificationResponse, LogitsRequest, ServiceInfo
from .service_utils import compact_json, configure_logging, elapsed_ms, read_image_body


SETTINGS = InferenceSettings.load()
configure_logging(SETTINGS.common.service_name)
LOGGER = logging.getLogger(__name__)


class ResNetEngine:
    """Owns one ONNX Runtime session with explicit CPU thread settings."""

    def __init__(self, settings: InferenceSettings) -> None:
        model_path = Path(settings.model_path)
        metadata_path = Path(settings.model_metadata_path)
        if not model_path.is_file():
            raise RuntimeError(f"model does not exist: {model_path}")
        if not metadata_path.is_file():
            raise RuntimeError(f"model metadata does not exist: {metadata_path}")

        self.metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        expected_metadata = {
            "architecture": "resnet50",
            "weights": "IMAGENET1K_V2",
            "onnx_opset": 18,
            "input_name": "image",
            "output_name": "logits",
        }
        if not isinstance(self.metadata, dict) or any(
            self.metadata.get(key) != value
            for key, value in expected_metadata.items()
        ):
            raise RuntimeError("model metadata does not match the frozen contract")
        options = ort.SessionOptions()
        options.intra_op_num_threads = settings.intra_op_threads
        options.inter_op_num_threads = settings.inter_op_threads
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(model_path),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )

        inputs = self.session.get_inputs()
        outputs = self.session.get_outputs()
        if len(inputs) != 1 or len(outputs) != 1:
            raise RuntimeError("model must expose exactly one input and one output")
        if inputs[0].name != "image" or list(inputs[0].shape) != [1, 3, 224, 224]:
            raise RuntimeError("model input does not match the frozen contract")
        if outputs[0].name != "logits" or list(outputs[0].shape) != [1, 1000]:
            raise RuntimeError("model output does not match the frozen contract")
        self.input_name = inputs[0].name
        self.output_name = outputs[0].name

    def infer(self, image: bytes) -> tuple[list[float], float, float]:
        preprocessing_started = time.perf_counter()
        tensor = preprocess_image(image)
        preprocess_ms = elapsed_ms(preprocessing_started)

        inference_started = time.perf_counter()
        output = self.session.run([self.output_name], {self.input_name: tensor})[0]
        inference_ms = elapsed_ms(inference_started)
        logits = np.asarray(output, dtype=np.float32).reshape(-1)
        if logits.size != 1000 or not np.isfinite(logits).all():
            raise RuntimeError("model returned invalid logits")
        return logits.tolist(), preprocess_ms, inference_ms


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.engine = ResNetEngine(SETTINGS)
    app.state.semaphore = asyncio.Semaphore(SETTINGS.max_inflight)
    timeout = httpx.Timeout(SETTINGS.downstream_timeout_seconds)
    limits = httpx.Limits(max_connections=128, max_keepalive_connections=32)
    app.state.client = httpx.AsyncClient(
        timeout=timeout,
        limits=limits,
        trust_env=False,
    )
    yield
    await app.state.client.aclose()


app = FastAPI(
    title="ResNet-50 CPU Inference",
    version=__version__,
    lifespan=lifespan,
)


@app.get("/livez", response_model=ServiceInfo)
async def livez() -> ServiceInfo:
    return ServiceInfo(service=SETTINGS.common.service_name, version=__version__, ready=True)


@app.get("/readyz", response_model=ServiceInfo)
async def readyz(request: Request) -> ServiceInfo:
    ready = getattr(request.app.state, "engine", None) is not None
    if not ready:
        raise HTTPException(status_code=503, detail="model is not loaded")
    return ServiceInfo(service=SETTINGS.common.service_name, version=__version__, ready=True)


@app.post("/internal/v1/infer", response_model=ClassificationResponse)
async def infer(request: Request) -> ClassificationResponse:
    service_started = time.perf_counter()
    image = await read_image_body(request, SETTINGS.common.max_image_bytes)
    request_id = request.headers.get("x-request-id") or str(uuid.uuid4())

    try:
        async with request.app.state.semaphore:
            logits, preprocess_ms, inference_ms = await asyncio.to_thread(
                request.app.state.engine.infer, image
            )
    except InvalidImage as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        LOGGER.exception("model inference failed")
        raise HTTPException(status_code=500, detail="model inference failed") from exc

    post_request = LogitsRequest(
        request_id=request_id,
        logits=logits,
        preprocess_ms=preprocess_ms,
        inference_ms=inference_ms,
        inference_pod=SETTINGS.common.pod_name,
    )
    try:
        response = await request.app.state.client.post(
            f"{SETTINGS.postprocessor_url}/internal/v1/postprocess",
            json=post_request.model_dump(),
        )
        response.raise_for_status()
        result = ClassificationResponse.model_validate(response.json())
    except httpx.TimeoutException as exc:
        raise HTTPException(status_code=504, detail="postprocessor timed out") from exc
    except (httpx.HTTPError, ValueError) as exc:
        raise HTTPException(status_code=502, detail="postprocessor failed") from exc

    result.timings.inference_service_ms = elapsed_ms(service_started)
    LOGGER.info(
        compact_json(
            {
                "event": "inference_complete",
                "request_id": request_id,
                "preprocess_ms": preprocess_ms,
                "inference_ms": inference_ms,
                "service_ms": result.timings.inference_service_ms,
            }
        )
    )
    return result
