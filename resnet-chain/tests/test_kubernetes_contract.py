from __future__ import annotations

import unittest
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]


def load_documents(name: str) -> list[dict]:
    with (ROOT / "k8s" / name).open(encoding="utf-8") as source:
        return [document for document in yaml.safe_load_all(source) if document]


class KubernetesContractTest(unittest.TestCase):
    def test_inference_is_the_bounded_target(self) -> None:
        documents = load_documents("inference.yaml")
        deployment = next(item for item in documents if item["kind"] == "Deployment")
        container = deployment["spec"]["template"]["spec"]["containers"][0]

        self.assertEqual(deployment["metadata"]["name"], "resnet-inference")
        self.assertEqual(deployment["spec"]["replicas"], 1)
        self.assertEqual(container["name"], "inference")
        self.assertEqual(container["resources"]["requests"]["cpu"], "300m")
        self.assertEqual(container["resources"]["limits"]["cpu"], "300m")
        self.assertEqual(
            deployment["spec"]["template"]["spec"]["nodeSelector"],
            {"papa-trackb-worker": "true"},
        )
        self.assertEqual(
            deployment["spec"]["template"]["spec"]["topologySpreadConstraints"][0][
                "maxSkew"
            ],
            1,
        )

    def test_gateway_uses_declared_node_port(self) -> None:
        documents = load_documents("gateway.yaml")
        service = next(item for item in documents if item["kind"] == "Service")
        self.assertEqual(service["spec"]["type"], "NodePort")
        self.assertEqual(service["spec"]["ports"][0]["nodePort"], 32090)

    def test_every_container_has_probes_and_limits(self) -> None:
        for filename in ("gateway.yaml", "inference.yaml", "postprocessor.yaml"):
            deployment = next(
                item for item in load_documents(filename) if item["kind"] == "Deployment"
            )
            container = deployment["spec"]["template"]["spec"]["containers"][0]
            self.assertIn("startupProbe", container)
            self.assertIn("readinessProbe", container)
            self.assertIn("livenessProbe", container)
            self.assertIn("requests", container["resources"])
            self.assertIn("limits", container["resources"])


if __name__ == "__main__":
    unittest.main()

