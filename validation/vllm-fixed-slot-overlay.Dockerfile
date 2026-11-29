# syntax=docker/dockerfile:1.7
# check=skip=InvalidBaseImagePlatform

# Official vLLM nightly, Linux/AMD64 manifest, built from VLLM_BASE_COMMIT.
# It already contains the CUDA/NIXL runtime and native kernels for SM90+SM100.
ARG VLLM_BASE_IMAGE=docker.io/vllm/vllm-openai@sha256:9506521f790c4cd2dc652b373126dd959feeb9810cf865b76966eb96582a5d82
FROM ${VLLM_BASE_IMAGE} AS runtime-overlay

ARG VLLM_BASE_IMAGE
ARG VLLM_BASE_COMMIT=70b67cf80585b671b57ea748232ff6c68e7ba4d7
ARG VLLM_OVERLAY_COMMIT
ARG VLLM_OVERLAY_BUILD_URL

USER root

# Fail closed if the pinned image is ever changed without regenerating the
# origin-file manifest. The hashes are from VLLM_BASE_COMMIT, not a local
# checkout, and establish that this Python-only overlay has the expected base.
COPY validation/vllm-fixed-slot-overlay-base.sha256 /tmp/base.sha256
RUN set -eu; \
    test "${VLLM_BUILD_COMMIT}" = "${VLLM_BASE_COMMIT}"; \
    site_packages="$(python3 -c 'import pathlib, vllm; print(pathlib.Path(vllm.__file__).resolve().parent.parent)')"; \
    cd "${site_packages}"; \
    sha256sum -c /tmp/base.sha256

COPY vllm/distributed/elastic_ep/elastic_execute.py /tmp/vllm-overlay/vllm/distributed/elastic_ep/elastic_execute.py
COPY vllm/distributed/elastic_ep/external_elastic_ep.py /tmp/vllm-overlay/vllm/distributed/elastic_ep/external_elastic_ep.py
COPY vllm/distributed/device_communicators/all2all.py /tmp/vllm-overlay/vllm/distributed/device_communicators/all2all.py
COPY vllm/distributed/device_communicators/base_device_communicator.py /tmp/vllm-overlay/vllm/distributed/device_communicators/base_device_communicator.py
COPY vllm/distributed/device_communicators/mooncake_ep.py /tmp/vllm-overlay/vllm/distributed/device_communicators/mooncake_ep.py
COPY vllm/engine/protocol.py /tmp/vllm-overlay/vllm/engine/protocol.py
COPY vllm/entrypoints/serve/elastic_ep/api_router.py /tmp/vllm-overlay/vllm/entrypoints/serve/elastic_ep/api_router.py
COPY vllm/v1/engine/__init__.py /tmp/vllm-overlay/vllm/v1/engine/__init__.py
COPY vllm/v1/engine/async_llm.py /tmp/vllm-overlay/vllm/v1/engine/async_llm.py
COPY vllm/v1/engine/core.py /tmp/vllm-overlay/vllm/v1/engine/core.py
COPY vllm/v1/engine/core_client.py /tmp/vllm-overlay/vllm/v1/engine/core_client.py
COPY vllm/v1/fault_tolerance/engine_core_sentinel.py /tmp/vllm-overlay/vllm/v1/fault_tolerance/engine_core_sentinel.py
COPY vllm/v1/worker/gpu/dp_utils.py /tmp/vllm-overlay/vllm/v1/worker/gpu/dp_utils.py
COPY vllm/v1/worker/gpu_worker.py /tmp/vllm-overlay/vllm/v1/worker/gpu_worker.py
COPY vllm/v1/worker/sentinel/gpu_worker_sentinel.py /tmp/vllm-overlay/vllm/v1/worker/sentinel/gpu_worker_sentinel.py

RUN python3 - <<'PY'
from pathlib import Path
from shutil import copy2

import vllm

package = Path(vllm.__file__).resolve().parent
overlay = Path("/tmp/vllm-overlay/vllm")
for source in overlay.rglob("*.py"):
    destination = package / source.relative_to(overlay)
    destination.parent.mkdir(parents=True, exist_ok=True)
    copy2(source, destination)
PY

RUN set -eu; \
    python3 -m compileall -q "$(python3 -c 'import pathlib, vllm; print(pathlib.Path(vllm.__file__).resolve().parent)')"; \
    python3 -c 'import importlib.util; assert importlib.util.find_spec("nixl_ep") is not None'; \
    python3 -c 'from vllm.v1.engine import ReconfigureDistributedRequest as R; assert "old_data_parallel_size" in R.__struct_fields__'; \
    python3 -c 'from vllm.v1.worker.gpu_worker import Worker; assert hasattr(Worker, "complete_fixed_slot_replacement")'; \
    python3 -c 'import inspect; from vllm.v1.worker.gpu import dp_utils; assert "getattr(get_dp_group()" in inspect.getsource(dp_utils.sync_cudagraph_and_dp_padding)'; \
    rm -rf /tmp/vllm-overlay /tmp/base.sha256

ENV VLLM_OVERLAY_COMMIT=${VLLM_OVERLAY_COMMIT} \
    VLLM_OVERLAY_BUILD_URL=${VLLM_OVERLAY_BUILD_URL} \
    VLLM_OVERLAY_BASE_COMMIT=${VLLM_BASE_COMMIT} \
    VLLM_OVERLAY_BASE_IMAGE=${VLLM_BASE_IMAGE}

LABEL org.opencontainers.image.revision=${VLLM_OVERLAY_COMMIT} \
      org.opencontainers.image.url=${VLLM_OVERLAY_BUILD_URL} \
      ai.vllm.overlay.commit=${VLLM_OVERLAY_COMMIT} \
      ai.vllm.overlay.base.commit=${VLLM_BASE_COMMIT} \
      ai.vllm.overlay.base.image=${VLLM_BASE_IMAGE}
