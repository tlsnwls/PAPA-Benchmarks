"""Small helpers shared by HTTP services."""

from __future__ import annotations

import json
import logging
import sys
import time
from typing import Any

from fastapi import HTTPException, Request


ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/png"}


def configure_logging(service: str) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format=f'%(asctime)s service={service} level=%(levelname)s message="%(message)s"',
        stream=sys.stdout,
        force=True,
    )


async def read_image_body(request: Request, max_bytes: int) -> bytes:
    content_type = request.headers.get("content-type", "").split(";", 1)[0].lower()
    if content_type not in ALLOWED_IMAGE_TYPES:
        raise HTTPException(
            status_code=415,
            detail="Content-Type must be image/jpeg or image/png",
        )

    declared_length = request.headers.get("content-length")
    if declared_length:
        try:
            if int(declared_length) > max_bytes:
                raise HTTPException(status_code=413, detail="image is too large")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="invalid Content-Length") from exc

    body = await request.body()
    if not body:
        raise HTTPException(status_code=400, detail="image body is empty")
    if len(body) > max_bytes:
        raise HTTPException(status_code=413, detail="image is too large")
    return body


def elapsed_ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000.0, 3)


def compact_json(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"), ensure_ascii=True)

