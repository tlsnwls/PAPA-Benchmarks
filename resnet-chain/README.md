# PAPA ResNet Chain

PAPA ResNet Chain is a small, reproducible CPU-only inference application for
Kubernetes autoscaling research. It runs a real pretrained ResNet-50 model in a
three-service request path without KServe, Ray, a service mesh, dynamic batching,
or artificial CPU busy loops.

The application is intentionally narrow. It represents one CPU-bound image
classification service class; it does not claim to represent every AI model.

## Architecture

```text
client -> resnet-gateway -> resnet-inference -> resnet-postprocessor
```

`resnet-inference` is the only autoscaling target. The gateway and postprocessor
remain at one replica. Image decoding, resize, normalization, and ONNX inference
run in the target container. Only the 1000 output logits cross the final internal
service boundary.

## Frozen software and model contract

- Python 3.12
- Torch 2.13.0 and TorchVision 0.28.0 in the image build stage only
- TorchVision `ResNet50_Weights.IMAGENET1K_V2`, never the mutable `DEFAULT` alias
- ONNX opset 18
- ONNX Runtime CPU 1.30.0 in the runtime image
- one Uvicorn worker per Pod
- one ONNX intra-op thread and one inter-op thread
- batch size 1; no dynamic batching
- resize shorter edge to 232, center crop to 224, then ImageNet normalization

TorchVision documents the selected weight identity, 224 crop, 232 resize, and
normalization at:

https://docs.pytorch.org/vision/main/models/generated/torchvision.models.resnet50.html

The multi-stage Docker build downloads the published TorchVision weights, exports
the model, validates the ONNX graph, and copies only the ONNX model and labels to
the runtime image. A running Pod does not download a model.

## Public API

```text
POST /v1/classify
Content-Type: image/jpeg or image/png
Body: encoded image bytes, at most 2 MiB by default
```

Example response:

```json
{
  "schema_version": 1,
  "request_id": "example-1",
  "model": "resnet50",
  "weights": "IMAGENET1K_V2",
  "top_k": [
    {"index": 701, "label": "parachute", "score": 0.92}
  ],
  "timings": {
    "preprocess_ms": 4.1,
    "inference_ms": 85.3,
    "postprocess_ms": 0.4,
    "inference_service_ms": 91.2,
    "gateway_ms": 94.6
  },
  "pods": {
    "gateway": "resnet-gateway-...",
    "inference": "resnet-inference-...",
    "postprocessor": "resnet-postprocessor-..."
  }
}
```

The response records Pod names for routing validation. PAPA does not consume
response timings, request rate, classification labels, or application latency.

Health endpoints:

- `/livez`: local process liveness
- `/readyz`: local resource readiness; the inference endpoint succeeds only after
  the model is loaded
- gateway `/v1/chain-ready`: verifies that the inference service is reachable

## Workload corpus

The workload uses the validation split of **Imagenette 320** (the Imagenette
"Full Download"), a public 10-class
ImageNet subset maintained by fast.ai. It is downloadable without an account and
its WordNet classes map directly to ImageNet-1K output indices.

Official description and downloads:

https://github.com/fastai/imagenette

Prepare a deterministic 100-image corpus, ten images per class:

```bash
python3 scripts/prepare_imagenette.py \
  --output workload/imagenette \
  --images-per-class 10 \
  --seed 20260914
```

The generated `manifest.json` records every relative path, WordNet ID, and
expected ImageNet class index. The selected image bytes are not stored in this
source package.

A wrong top-1 prediction is a semantic accuracy observation, not an application
failure. Application validity requires a successful request, the fixed API
schema, the correct model identity, valid top-k probabilities, and a complete
three-Pod path.

## Build

The build machine requires Docker or another compatible OCI builder and outbound
access to Python package indexes and the published TorchVision weights.

```bash
docker build -t papa-resnet-chain:0.1.0 .
```

The final image includes all three service roles. Kubernetes selects a role by
changing the Uvicorn module in the container arguments.

Before deployment, make the image available to **both** worker nodes. Use either
an OCI registry reachable by the cluster or import the same locally built image
into each k3s worker. If a registry name is used, update all three Deployment
images before applying the manifests.

## Deploy

The manifests expect both worker nodes to have this label, already used by the
PAPA Track B cluster:

```text
papa-trackb-worker=true
```

Apply the application:

```bash
kubectl apply -k k8s

kubectl -n resnet-app rollout status deployment/resnet-postprocessor --timeout=300s
kubectl -n resnet-app rollout status deployment/resnet-inference --timeout=300s
kubectl -n resnet-app rollout status deployment/resnet-gateway --timeout=300s

kubectl -n resnet-app get pods -o wide
```

The public gateway is a NodePort on port `32090`. Choose a worker address that is
reachable from the workload generator:

```bash
export GATEWAY_URL=http://WORKER_ADDRESS:32090
curl --fail --show-error "$GATEWAY_URL/v1/chain-ready"
```

## Functional smoke test

Prepare Imagenette first, then run ten sequential requests:

```bash
python3 scripts/smoke_test.py \
  --url "$GATEWAY_URL" \
  --manifest workload/imagenette/manifest.json \
  --count 10
```

For a short k6 arrival-rate smoke test, select one manifest entry:

```bash
IMAGE_RELATIVE_PATH="$(jq -r '.images[0].path' workload/imagenette/manifest.json)"
EXPECTED_CLASS_INDEX="$(jq -r '.images[0].expected_index' workload/imagenette/manifest.json)"

GATEWAY_URL="$GATEWAY_URL" \
IMAGE_FILE="workload/imagenette/$IMAGE_RELATIVE_PATH" \
EXPECTED_CLASS_INDEX="$EXPECTED_CLASS_INDEX" \
RPS=1 DURATION=30s \
k6 run workload/smoke.js
```

Do not begin capacity calibration unless both smoke tests have zero HTTP and
application-validation failures.

## R1 fixed-replica capacity characterization

R1 locates a usable transition region before any autoscaling policy is enabled.
It keeps all three Deployments at one replica and runs the same deterministic
100-image corpus for 180 seconds at 1, 2, 3, and 4 RPS. The inference target
remains at a 300m CPU request and limit. Prometheus remains on the existing
20-second scrape contract.

Set the two externally reachable endpoints in the shell that starts the runner:

```bash
export GATEWAY_URL=http://WORKER_ADDRESS:32090
export PROMETHEUS_URL=http://PROMETHEUS_ADDRESS:PORT
```

Run the read-only preflight and then the campaign:

```bash
./scripts/run_resnet_r1_characterization.sh --check
./scripts/run_resnet_r1_characterization.sh --run
```

Results are written below `run/resnet-r1-characterization/`. Each RPS has an
independent attempt directory, while `campaign-summary.json` and
`campaign-report.csv` contain the comparison. High latency, HTTP failures,
dropped iterations, or failure to deliver the planned high-RPS arrival rate are
recorded as saturation outcomes; they do not make an otherwise complete run
technically invalid.

The 20-second scrape interval and the 20-second Prometheus range-query step are
recorded separately. Counter rates use a 60-second lookback so a single delayed
scrape does not erase an otherwise usable evaluation point. Telemetry validity
uses complete stage coverage, mean source cadence, and a bounded maximum gap;
it does not require every individual scrape gap to equal 20 seconds exactly.

Only a technically invalid rate may be repeated:

```bash
./scripts/run_resnet_r1_characterization.sh \
  --retry-rate 3 \
  --campaign-dir run/resnet-r1-characterization/CAMPAIGN_DIRECTORY
```

R1 does not test traffic distribution across replicas. After its curve identifies
a transition load, a separate R2 experiment holds that load fixed and compares
inference replicas 1, 2, and 4.

### R1.5 transition probe at 2.5 RPS

When R1 shows clean delivery at 2 RPS and saturation at 3 RPS, run one
fixed-replica midpoint probe before choosing the R2 workload. The probe encodes
2.5 RPS as five iterations per two seconds because k6 requires an integer
arrival `rate`.

```bash
./scripts/run_resnet_r1_transition_probe.sh --check
./scripts/run_resnet_r1_transition_probe.sh --run
```

The probe runs for 180 seconds with all three services fixed at one replica and
the inference CPU request/limit fixed at 300m/300m. It reuses the same frozen
100-image corpus, 20-second Prometheus scrape interval, 20-second query step,
60-second counter-rate lookback, cluster monitor, and technical-validity rules
as R1 v2.

Results are written below `run/resnet-r1-transition-probe/`. Send the single
campaign archive produced there for analysis. This probe does not modify or
append to the completed 1, 2, 3, and 4 RPS campaign.

### Reanalyzing a campaign created by R1 v1

R1 v1 incorrectly treated query resolution as scrape cadence and rejected
bounded cAdvisor jitter. Replace the runner and analyzer with this package, then
reanalyze the preserved evidence without repeating the load:

```bash
python3 scripts/resnet_r1_analyze.py \
  --reanalyze-campaign run/resnet-r1-characterization/CAMPAIGN_DIRECTORY
```

The command preserves the prior campaign files as `campaign-summary-v1.json`,
`campaign-report-v1.csv`, and each attempt's `result-v1.json`. It then writes the
version 2 classification to the ordinary result paths. No cluster mutation or
new load is performed.

## Developer verification

Unit tests cover preprocessing, top-k conversion, and the Kubernetes contract.
The HTTP integration test starts all three services with a tiny constant-output
ONNX graph, then sends a real JPEG through the public endpoint. It does not
download the production model.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt -r requirements-test.txt
.venv/bin/python -m pip install --no-deps -e .
.venv/bin/python -m unittest discover -s tests -v
```

## Kubernetes resource contract

| Deployment | Replicas | CPU request/limit | Memory request/limit |
|---|---:|---:|---:|
| `resnet-gateway` | 1 fixed | 100m / 200m | 128Mi / 256Mi |
| `resnet-inference` | 1 initially, 1-4 later | 300m / 300m | 384Mi / 768Mi |
| `resnet-postprocessor` | 1 fixed | 100m / 200m | 128Mi / 256Mi |

The inference Deployment uses a hostname topology-spread constraint so replicas
are balanced across the two eligible workers. Its container name is `inference`,
which is the name PAPA must use for cAdvisor metric selection.

## Scope

This package provides the application, model build, public dataset preparation,
strict functional validation, Kubernetes deployment, and the R1 fixed-replica
capacity characterization. R1 reports the measured curve; it does not silently
freeze an RPS knee, define an application SLO, or enable an autoscaling policy.
Those decisions are made only after inspecting technically valid R1 evidence.

## Licensing and upstream artifacts

The application code is provided under Apache License 2.0. TorchVision model
weights and Imagenette images remain subject to their upstream terms. Consult the
upstream projects before redistribution; this package downloads them from their
published sources rather than republishing them.
