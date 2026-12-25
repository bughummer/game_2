# Stage image: what every SageMaker Processing and Training job runs.
#
# The jobs start `python -m jobs.<stage>.main` (backend/orchestration/sagemaker.py), so this image
# carries the engine (ml_engine/) and the stage entrypoints (jobs/) with their libraries. It is not
# the control-plane image (the root Dockerfile): no web server, no MCP, no proxy baked in.
#
# Build from the repository root, push to ECR, and set ML_FACTORY_STAGE_IMAGE_URI to the pushed
# image BY DIGEST (infra/server/README.md, "Stage image").
#
#   docker build -f container/Dockerfile -t ml-factory-stage .
#
# Behind a proxy, pass it as build args only. They are used while building and are NOT kept in the
# image: inside SageMaker the corporate proxy is unreachable and would break every S3 call.
#
#   docker build -f container/Dockerfile --build-arg http_proxy=... --build-arg https_proxy=... .
FROM python:3.12-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /opt/ml-factory

COPY pyproject.toml README.md ./
COPY ml_engine ./ml_engine
COPY jobs ./jobs

# jobs: boto3 for S3; models: xgboost; dictionary: openpyxl for data-dictionary uploads.
RUN pip install ".[jobs,models,dictionary]" && \
    chmod -R a+rX /opt/ml-factory

# SageMaker sets the working directory itself; make the stage modules importable from anywhere.
ENV PYTHONPATH=/opt/ml-factory
