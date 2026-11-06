"""Public ingress for the ResNet request chain."""

from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, HTTPException, Request

from . import __version__
from .config import GatewaySettings
from .schemas import ClassificationResponse, ServiceInfo
from .service_utils import compact_json, configure_logging, elapsed_ms, read_image_body


SETTINGS = GatewaySettings.load()
configure_logging(SETTINGS.common.service_name)
LOGGER = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    timeout = httpx.Timeout(SETTINGS.downstream_timeout_seconds)
    limits = httpx.Limits(
            max_connections=SETTINGS.downstream_max_connections, 
            max_keepalive_connections=SETTINGS.downstream_max_keepalive_connections,
    )
    app.state.client = httpx.AsyncClient(
        timeout=timeout,
        limits=limits,
        trust_env=False,
    )
    yield
    await app.state.client.aclose()


app = FastAPI(
    title="ResNet Chain Gateway",
    version=__version__,
    lifespan=lifespan,
)


@app.get("/livez", response_model=ServiceInfo)
async def livez() -> ServiceInfo:
    return ServiceInfo(service=SETTINGS.common.service_name, version=__version__, ready=True)


@app.get("/readyz", response_model=ServiceInfo)
async def readyz() -> ServiceInfo:
    return ServiceInfo(service=SETTINGS.common.service_name, version=__version__, ready=True)


@app.get("/v1/chain-ready")
async def chain_ready(request: Request) -> dict[str, object]:
    try:
        response = await request.app.state.client.get(
            f"{SETTINGS.inference_url}/readyz"
        )
        response.raise_for_status()
    except (httpx.HTTPError, ValueError) as exc:
        raise HTTPException(status_code=503, detail="inference service is not ready") from exc
    return {"ready": True, "inference": response.json()}


@app.post("/v1/classify", response_model=ClassificationResponse)
async def classify(request: Request) -> ClassificationResponse:
    started = time.perf_counter()
    image = await read_image_body(request, SETTINGS.common.max_image_bytes)
    request_id = request.headers.get("x-request-id") or str(uuid.uuid4())
    content_type = request.headers.get("content-type", "image/jpeg").split(";", 1)[0]

    try:
        response = await request.app.state.client.post(
            f"{SETTINGS.inference_url}/internal/v1/infer",
            content=image,
            headers={
                "content-type": content_type,
                "x-request-id": request_id,
            },
        )
        response.raise_for_status()
        result = ClassificationResponse.model_validate(response.json())
    except httpx.TimeoutException as exc:
        raise HTTPException(status_code=504, detail="inference service timed out") from exc
    except (httpx.HTTPError, ValueError) as exc:
        raise HTTPException(status_code=502, detail="inference service failed") from exc

    result.timings.gateway_ms = elapsed_ms(started)
    result.pods.gateway = SETTINGS.common.pod_name
    LOGGER.info(
        compact_json(
            {
                "event": "classification_complete",
                "request_id": request_id,
                "gateway_ms": result.timings.gateway_ms,
                "inference_pod": result.pods.inference,
            }
        )
    )
    return result
