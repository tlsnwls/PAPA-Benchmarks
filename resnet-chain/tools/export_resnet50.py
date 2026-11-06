#!/usr/bin/env python3
"""Export TorchVision ResNet-50 IMAGENET1K_V2 to a self-contained ONNX model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import onnx
import torch
import torchvision
from torchvision.models import ResNet50_Weights, resnet50


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.output_dir / "resnet50.onnx"
    labels_path = args.output_dir / "labels.json"
    metadata_path = args.output_dir / "model-metadata.json"

    weights = ResNet50_Weights.IMAGENET1K_V2
    model = resnet50(weights=weights).eval()
    sample = torch.zeros((1, 3, 224, 224), dtype=torch.float32)
    with torch.inference_mode():
        torch.onnx.export(
            model,
            sample,
            model_path,
            input_names=["image"],
            output_names=["logits"],
            opset_version=18,
            do_constant_folding=True,
            dynamo=False,
        )

    exported = onnx.load(model_path)
    onnx.checker.check_model(exported)
    labels_path.write_text(
        json.dumps(list(weights.meta["categories"]), indent=2) + "\n",
        encoding="utf-8",
    )
    metadata = {
        "schema_version": 1,
        "architecture": "resnet50",
        "weights": "IMAGENET1K_V2",
        "framework": "torchvision",
        "torch_version": torch.__version__,
        "torchvision_version": torchvision.__version__,
        "onnx_opset": 18,
        "input_name": "image",
        "input_shape": [1, 3, 224, 224],
        "output_name": "logits",
        "output_shape": [1, 1000],
        "preprocessing": {
            "resize_shorter_edge": 232,
            "center_crop": 224,
            "interpolation": "bilinear",
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
        },
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"exported model to {model_path}")


if __name__ == "__main__":
    main()

