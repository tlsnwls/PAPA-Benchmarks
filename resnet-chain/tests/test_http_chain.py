"""End-to-end HTTP contract test for the three-service request path.

The test creates a tiny constant-output ONNX model.  It verifies service wiring,
image preprocessing, ONNX Runtime execution, postprocessing, and the public API
without downloading the production ResNet-50 weights.
"""

from __future__ import annotations

import io
import json
import os
import socket
import subprocess
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

import onnx
from onnx import TensorProto, helper
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_ready(url: str, processes: list[subprocess.Popen[str]]) -> None:
    deadline = time.monotonic() + 30
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        for process in processes:
            if process.poll() is not None:
                stdout, _ = process.communicate(timeout=1)
                raise AssertionError(
                    f"service exited with {process.returncode}:\n{stdout}"
                )
        try:
            with urllib.request.urlopen(url, timeout=1) as response:
                if response.status == 200:
                    return
        except (urllib.error.URLError, TimeoutError) as exc:
            last_error = exc
        time.sleep(0.1)
    raise AssertionError(f"service did not become ready: {url}: {last_error}")


def _write_test_model(path: Path) -> None:
    logits = [0.0] * 1000
    logits[701] = 10.0
    constant = helper.make_tensor(
        name="constant_logits",
        data_type=TensorProto.FLOAT,
        dims=[1, 1000],
        vals=logits,
    )
    graph = helper.make_graph(
        nodes=[helper.make_node("Constant", [], ["logits"], value=constant)],
        name="constant-resnet-contract-model",
        inputs=[helper.make_tensor_value_info("image", TensorProto.FLOAT, [1, 3, 224, 224])],
        outputs=[helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 1000])],
    )
    model = helper.make_model(
        graph,
        producer_name="papa-resnet-chain-test",
        opset_imports=[helper.make_opsetid("", 18)],
    )
    onnx.checker.check_model(model)
    onnx.save(model, path)


class HttpChainTest(unittest.TestCase):
    def test_public_request_crosses_all_three_services(self) -> None:
        ports = [_free_port() for _ in range(3)]
        gateway_port, inference_port, postprocessor_port = ports
        processes: list[subprocess.Popen[str]] = []

        with tempfile.TemporaryDirectory() as temporary:
            temporary_path = Path(temporary)
            model_path = temporary_path / "test.onnx"
            metadata_path = temporary_path / "model-metadata.json"
            labels_path = temporary_path / "labels.json"
            _write_test_model(model_path)
            metadata_path.write_text(
                json.dumps(
                    {
                        "architecture": "resnet50",
                        "weights": "IMAGENET1K_V2",
                        "onnx_opset": 18,
                        "input_name": "image",
                        "output_name": "logits",
                    }
                ),
                encoding="utf-8",
            )
            labels = [f"class-{index}" for index in range(1000)]
            labels[701] = "parachute"
            labels_path.write_text(json.dumps(labels), encoding="utf-8")

            common_env = os.environ.copy()
            common_env["PYTHONUNBUFFERED"] = "1"
            service_specs = [
                (
                    "resnet_chain.postprocessor:app",
                    postprocessor_port,
                    {
                        "POD_NAME": "postprocessor-test-pod",
                        "LABELS_PATH": str(labels_path),
                    },
                ),
                (
                    "resnet_chain.inference:app",
                    inference_port,
                    {
                        "POD_NAME": "inference-test-pod",
                        "MODEL_PATH": str(model_path),
                        "MODEL_METADATA_PATH": str(metadata_path),
                        "POSTPROCESSOR_URL": f"http://127.0.0.1:{postprocessor_port}",
                    },
                ),
                (
                    "resnet_chain.gateway:app",
                    gateway_port,
                    {
                        "POD_NAME": "gateway-test-pod",
                        "INFERENCE_URL": f"http://127.0.0.1:{inference_port}",
                    },
                ),
            ]

            try:
                for module, port, extra_env in service_specs:
                    env = common_env | extra_env
                    processes.append(
                        subprocess.Popen(
                            [
                                os.fspath(Path(os.sys.executable)),
                                "-m",
                                "uvicorn",
                                module,
                                "--host",
                                "127.0.0.1",
                                "--port",
                                str(port),
                                "--no-access-log",
                            ],
                            cwd=PROJECT_ROOT,
                            env=env,
                            stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT,
                            text=True,
                        )
                    )

                _wait_ready(
                    f"http://127.0.0.1:{postprocessor_port}/readyz", processes
                )
                _wait_ready(
                    f"http://127.0.0.1:{inference_port}/readyz", processes
                )
                _wait_ready(
                    f"http://127.0.0.1:{gateway_port}/v1/chain-ready", processes
                )

                image_buffer = io.BytesIO()
                Image.new("RGB", (320, 240), color=(50, 100, 150)).save(
                    image_buffer, format="JPEG"
                )
                request = urllib.request.Request(
                    f"http://127.0.0.1:{gateway_port}/v1/classify",
                    data=image_buffer.getvalue(),
                    headers={
                        "Content-Type": "image/jpeg",
                        "X-Request-Id": "chain-test-request",
                    },
                    method="POST",
                )
                with urllib.request.urlopen(request, timeout=10) as response:
                    payload = json.load(response)

                self.assertEqual(payload["schema_version"], 1)
                self.assertEqual(payload["request_id"], "chain-test-request")
                self.assertEqual(payload["model"], "resnet50")
                self.assertEqual(payload["weights"], "IMAGENET1K_V2")
                self.assertEqual(payload["top_k"][0]["index"], 701)
                self.assertEqual(
                    payload["pods"],
                    {
                        "gateway": "gateway-test-pod",
                        "inference": "inference-test-pod",
                        "postprocessor": "postprocessor-test-pod",
                    },
                )
                self.assertGreaterEqual(payload["timings"]["gateway_ms"], 0)
                self.assertGreaterEqual(payload["timings"]["inference_ms"], 0)
            finally:
                for process in reversed(processes):
                    if process.poll() is None:
                        process.terminate()
                for process in reversed(processes):
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait(timeout=5)
                    if process.stdout is not None:
                        process.stdout.close()


if __name__ == "__main__":
    unittest.main()
