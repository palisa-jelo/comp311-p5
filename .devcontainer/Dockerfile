FROM python:3.11-slim-bookworm
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
ENV PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1 TOKENIZERS_PARALLELISM=false
RUN apt-get update && apt-get install -y --no-install-recommends git libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY requirements-common.txt /tmp/requirements-common.txt
RUN python -m pip install --no-cache-dir torch==2.7.1 --index-url ${TORCH_INDEX} \
    && python -m pip install --no-cache-dir -r /tmp/requirements-common.txt \
    && python -m pip check
WORKDIR /workspaces/lab5
