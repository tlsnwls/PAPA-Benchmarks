# PAPA benchmark applications

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25741702.svg)](https://doi.org/10.5281/zenodo.25741702)

This repository contains the two applications used to evaluate [PAPA](https://github.com/tlsnwls/PAPA) on Kubernetes. Pressure-service runs a fixed amount of work per request. ResNet-app measures how scaling one service affects response times across a chain of services.

| Application | Request path | Scaling target |
|---|---|---|
| [Pressure-service](pressure-service/) | The HTTP handler at `/burn` performs CPU-intensive work. | The HTTP service |
| [ResNet-app](resnet-chain/) | A gateway forwards an image to the inference service. A postprocessor converts the model output to probabilities and returns the five most likely classes. | The inference service only |

## Build and deploy

Use Docker to build the images and a configured `kubectl` client to deploy them. Run each block from the repository root. Check the active Kubernetes context before applying manifests.

```bash
kubectl config current-context
docker build -t papa-pressure-service:0.1.0 ./pressure-service
docker build -t papa-resnet-chain:0.1.1 ./resnet-chain
```

The ResNet-app build exports the pretrained ResNet-50 model to ONNX. Make the images available on each worker that can run the applications, or push them to a registry accessible to those workers. Check the image names and tags in the manifests and update them to match the images you made available.

### Pressure-service

```bash
kubectl apply -f pressure-service/k8s/pressure-service.yaml
kubectl -n pressure-service rollout status deployment/pressure-service
kubectl -n pressure-service get deployments,services
```

### ResNet-app

```bash
kubectl apply -k resnet-chain/k8s
kubectl -n resnet-app rollout status deployment/resnet-inference
kubectl -n resnet-app get deployments,services
```

The gateway and postprocessor each keep one replica. Configure the autoscaler to target `resnet-inference` and send client requests to the gateway so the measured latency includes all three services.

## Autoscaling experiments

The table describes the study settings. Check the deployed resource specifications and workload parameters before comparing a new run with the recorded results.

| Setting | Pressure-service | ResNet-app |
|---|---|---|
| Work per request | 650,000 iterations | One CPU inference on a 224 × 224 image |
| CPU request and limit per scaled replica | 300 mCPU each | 300 mCPU each |
| Replica range | 1 to 4 | 1 to 4 |
| Load duration after warm-up | 60 min | 30 min |
| Request rate | 49 to 234 requests/s | 1.5 to 4.4 requests/s |
| Workload | Replay derived from NASA HTTP logs | Step, Ramp and Trace |
| Client p95 interval | 20 s | 60 s |
| Latency objective | 800 ms | 800 ms |

ResNet-app used the same 100 Imagenette validation images across policies, ten per class. Each inference replica used one server worker, one intra-op thread and one inter-op thread. The batch size was one.

The separate single-node contention experiment used a 100 mCPU request and either a 300 mCPU limit or no CPU limit.

## Running an experiment

The manifests deploy the applications. To run an autoscaling comparison, configure monitoring, select one policy for the target and generate requests with the corresponding schedule. The study used k6 arrival-rate executors.

- [PAPA](https://github.com/tlsnwls/PAPA) documents the controller, policy settings and dry-run checks.
- [PAPA-datasets](https://github.com/tlsnwls/PAPA-datasets) contains the recorded outcomes. For Pressure-service, use the `target_rps` column in `data/pressure-service-closed-loop/service-windows.csv` for one run. For ResNet-app, use `data/resnet-app-closed-loop/workloads/` and the interpolation mode in `run-plan.csv`.

## License

The [MIT License](LICENSE) covers the original benchmark application code, build scripts, Kubernetes manifests and documentation in this repository.

Third-party software, base images, pretrained ResNet-50 weights (including ONNX exports), labels and input images are outside this grant. Check the applicable terms before redistributing a container image, model or input collection. See [TorchVision's model documentation](https://docs.pytorch.org/vision/stable/models.html) and the [Imagenette project](https://github.com/fastai/imagenette).
