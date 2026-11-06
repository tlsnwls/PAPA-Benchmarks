# ResNet-app

ResNet-app is a three-service image classification benchmark for evaluating
Kubernetes autoscaling. It runs ResNet-50 inference on the CPU. The PAPA
experiments scale the Inference Deployment; Gateway and Postprocessor forward
requests and format the results, respectively.

## Architecture

![ResNet-app service chain: clients send images to the Gateway, which forwards them to the Inference service. Inference runs ResNet-50 on the CPU and sends logits to the Postprocessor for softmax and top-five predictions.](docs/resnet-service-chain.png)

| Service | Role |
| --- | --- |
| Gateway | Receives image classification requests and forwards them to Inference. |
| Inference | Preprocesses images and runs ResNet-50 on the CPU, producing logits for 1,000 classes. This is the scaling target. |
| Postprocessor | Applies softmax and selects the five highest-scoring classes. |

## Build

Run the following from the `resnet-chain/` directory:

```bash
docker build -t papa-resnet-chain:0.1.1 .
```

The Docker build runs [the model exporter](resnet-chain/tools/export_resnet50.py) to
generate the ONNX model, metadata, and labels and copies them into the runtime
image. The repository does not need a separate ONNX model file to build.

## Deploy on Kubernetes

Make `papa-resnet-chain:0.1.1` available to the Kubernetes nodes before applying
the manifests. Either import the image into the nodes' container runtime or
push it to a registry the nodes can access and update the image reference in
[`k8s/kustomization.yaml`](resnet-chain/k8s/kustomization.yaml).

```bash
kubectl apply -k k8s
kubectl -n resnet-app get deployments,services
```

The manifests deploy the application. For autoscaling, use the ResNet-app
configuration examples in the [PAPA controller repository](https://github.com/tlsnwls/PAPA).

# Pressure-service

Pressure-service is a Go HTTP benchmark application that performs CPU-bound
work on its `/burn` endpoint. We use the same benchmark application for
single-node CPU pressure characterization and multi-node autoscaling
experiments. In the multi-node experiments, the `pressure-service` Deployment
is the scaling target.

## Build

From the `pressure-service/` directory, build the container image:

```bash
docker build -t papa-pressure-service:0.1.0 .
```

## Deploy on Kubernetes

The manifest targets the `pressure-service` namespace. Make the image available to
the Kubernetes nodes before deploying. If you use a registry, push the image
there and update the `image` field in
[`k8s/pressure-service.yaml`](pressure-service/k8s/pressure-service.yaml) to match.

```bash
kubectl apply -f k8s/pressure-service.yaml
kubectl -n pressure-service rollout status deployment/pressure-service
```

The application serves the benchmark workload. The autoscaling controller and
its pressure-service configuration are available in the
[PAPA controller repository](https://github.com/tlsnwls/PAPA).