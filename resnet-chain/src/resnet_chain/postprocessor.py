"""Convert ImageNet logits into stable top-k JSON output."""

from __future__ import annotations

import json
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request

from . import __version__
from .classification import top_k_softmax
from .config import PostprocessorSettings
from .schemas import (
    ChainPods,
    ChainTimings,
    ClassificationResponse,
    LogitsRequest,
    ServiceInfo,
)
from .service_utils import compact_json, configure_logging, elapsed_ms


SETTINGS = PostprocessorSettings.load()
configure_logging(SETTINGS.common.service_name)
LOGGER = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    path = Path(SETTINGS.labels_path)
    if not path.is_file():
        raise RuntimeError(f"labels do not exist: {path}")
    labels = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(labels, list) or len(labels) != 1000:
        raise RuntimeError("labels file must contain exactly 1000 strings")
    app.state.labels = [str(label) for label in labels]
    yield


app = FastAPI(
    title="ResNet Result Postprocessor",
    version=__version__,
    lifespan=lifespan,
)


@app.get("/livez", response_model=ServiceInfo)
async def livez() -> ServiceInfo:
    return ServiceInfo(service=SETTINGS.common.service_name, version=__version__, ready=True)


@app.get("/readyz", response_model=ServiceInfo)
async def readyz(request: Request) -> ServiceInfo:
    if getattr(request.app.state, "labels", None) is None:
        raise HTTPException(status_code=503, detail="labels are not loaded")
    return ServiceInfo(service=SETTINGS.common.service_name, version=__version__, ready=True)


@app.post("/internal/v1/postprocess", response_model=ClassificationResponse)
async def postprocess(payload: LogitsRequest, request: Request) -> ClassificationResponse:
    started = time.perf_counter()
    try:
        top_k = top_k_softmax(payload.logits, request.app.state.labels, SETTINGS.top_k)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    postprocess_ms = elapsed_ms(started)
    LOGGER.info(
        compact_json(
            {
                "event": "postprocess_complete",
                "request_id": payload.request_id,
                "postprocess_ms": postprocess_ms,
                "top1": top_k[0]["index"],
            }
        )
    )
    return ClassificationResponse(
        request_id=payload.request_id,
        model="resnet50",
        weights="IMAGENET1K_V2",
        top_k=top_k,
        timings=ChainTimings(
            preprocess_ms=payload.preprocess_ms,
            inference_ms=payload.inference_ms,
            postprocess_ms=postprocess_ms,
            inference_service_ms=0,
            gateway_ms=0,
        ),
        pods=ChainPods(
            inference=payload.inference_pod,
            postprocessor=SETTINGS.common.pod_name,
        ),
    )

