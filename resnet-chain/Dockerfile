FROM python:3.12-slim-bookworm AS model-exporter

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    TORCH_HOME=/tmp/torch-cache

WORKDIR /build
COPY requirements-export.txt ./
RUN python -m pip install --no-cache-dir -r requirements-export.txt
RUN python -m pip install --no-cache-dir \
      torch==2.13.0 torchvision==0.28.0 \
      --index-url https://download.pytorch.org/whl/cpu
COPY tools/export_resnet50.py ./tools/export_resnet50.py
RUN python tools/export_resnet50.py --output-dir /opt/model


FROM python:3.12-slim-bookworm AS runtime

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/opt/app/src \
    MODEL_PATH=/opt/model/resnet50.onnx \
    MODEL_METADATA_PATH=/opt/model/model-metadata.json \
    LABELS_PATH=/opt/model/labels.json \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1 \
    MALLOC_ARENA_MAX=2

RUN groupadd --gid 10001 app \
    && useradd --uid 10001 --gid app --no-create-home --shell /usr/sbin/nologin app

WORKDIR /opt/app
COPY requirements.txt pyproject.toml ./
COPY src ./src
RUN python -m pip install --no-cache-dir -r requirements.txt \
    && python -m pip install --no-cache-dir --no-deps .
COPY --from=model-exporter --chown=app:app /opt/model /opt/model

USER 10001:10001
EXPOSE 8080

CMD ["uvicorn", "resnet_chain.gateway:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "1", "--no-access-log"]
