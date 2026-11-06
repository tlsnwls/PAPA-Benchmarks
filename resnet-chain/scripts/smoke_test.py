#!/usr/bin/env python3
"""Exercise the public chain API with an Imagenette corpus manifest."""

from __future__ import annotations

import argparse
import json
import urllib.error
import urllib.request
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True, help="Gateway base URL")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--timeout", type=float, default=30.0)
    return parser.parse_args()


def _get_json(url: str, timeout: float) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return json.load(response)


def _classify(url: str, image: bytes, request_id: str, timeout: float) -> dict:
    request = urllib.request.Request(
        url,
        data=image,
        method="POST",
        headers={
            "Content-Type": "image/jpeg",
            "X-Request-Id": request_id,
        },
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        if response.status != 200:
            raise RuntimeError(f"unexpected HTTP status: {response.status}")
        return json.load(response)


def _validate_response(payload: dict, request_id: str) -> None:
    if payload.get("schema_version") != 1:
        raise RuntimeError("unexpected response schema")
    if payload.get("request_id") != request_id:
        raise RuntimeError("request_id was not preserved across the chain")
    if payload.get("model") != "resnet50" or payload.get("weights") != "IMAGENET1K_V2":
        raise RuntimeError("unexpected model identity")
    top_k = payload.get("top_k")
    if not isinstance(top_k, list) or len(top_k) != 5:
        raise RuntimeError("top_k must contain five entries")
    if not all(0 <= item.get("index", -1) < 1000 for item in top_k):
        raise RuntimeError("top_k contains an invalid class index")
    pods = payload.get("pods", {})
    if not all(pods.get(name) for name in ("gateway", "inference", "postprocessor")):
        raise RuntimeError("response does not identify every serving pod")


def main() -> None:
    args = parse_args()
    if args.count <= 0:
        raise SystemExit("--count must be positive")
    base_url = args.url.rstrip("/")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    entries = manifest.get("images", [])[: args.count]
    if len(entries) < args.count:
        raise SystemExit("manifest does not contain enough images")

    ready = _get_json(f"{base_url}/v1/chain-ready", args.timeout)
    if ready.get("ready") is not True:
        raise RuntimeError("chain is not ready")

    valid = 0
    correct = 0
    timings: list[float] = []
    for number, entry in enumerate(entries, start=1):
        request_id = f"smoke-{number:04d}"
        image_path = args.manifest.parent / entry["path"]
        try:
            response = _classify(
                f"{base_url}/v1/classify",
                image_path.read_bytes(),
                request_id,
                args.timeout,
            )
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"classification failed: HTTP {exc.code}: {detail}") from exc
        _validate_response(response, request_id)
        valid += 1
        correct += int(response["top_k"][0]["index"] == entry["expected_index"])
        timings.append(float(response["timings"]["gateway_ms"]))

    print(
        json.dumps(
            {
                "requests": len(entries),
                "application_valid": valid,
                "top1_matches_dataset": correct,
                "mean_gateway_ms": sum(timings) / len(timings),
                "max_gateway_ms": max(timings),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

