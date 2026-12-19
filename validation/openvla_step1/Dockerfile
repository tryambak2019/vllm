# syntax=docker/dockerfile:1.27@sha256:4edf897a3ffa55b89f906fc8cc78afdb3f1834cc9c7083565e611a8a7d5fe99e

ARG VLLM_RUNTIME_IMAGE
FROM ${VLLM_RUNTIME_IMAGE} AS openvla-step1

ARG VLLM_VALIDATION_COMMIT
ARG VLLM_VALIDATION_BUILD_URL

USER root

COPY validation/openvla_step1/vllm-requirements.txt /tmp/openvla-vllm.txt
RUN --mount=type=cache,target=/opt/uv/cache \
    env -u UV_OVERRIDE uv pip install --system --no-deps \
        --require-hashes -r /tmp/openvla-vllm.txt

# Dataset tooling is needed only by the CPU staging function. Keep it isolated
# so validation dependencies cannot replace the tested vLLM CUDA stack.
COPY validation/openvla_step1/runtime-requirements.txt /tmp/openvla-stage.txt
RUN --mount=type=cache,target=/opt/uv/cache \
    uv python install 3.14.11 \
    && uv venv /opt/openvla-stage --python 3.14.11 \
    && env -u UV_OVERRIDE uv pip install \
        --python /opt/openvla-stage/bin/python \
        --require-hashes -r /tmp/openvla-stage.txt

# Isolate OpenVLA's published Transformers 4.40 reference stack from vLLM's
# current runtime. The two stacks share neither Python nor site-packages.
COPY validation/openvla_step1/reference-requirements.txt /tmp/openvla-reference.txt
RUN --mount=type=cache,target=/opt/uv/cache \
    uv python install 3.11.9 \
    && uv venv /opt/openvla-reference --python 3.11.9 \
    && env -u UV_OVERRIDE uv pip install \
        --python /opt/openvla-reference/bin/python \
        --require-hashes -r /tmp/openvla-reference.txt

COPY validation/openvla_step1 /opt/openvla-step1
RUN python3 -m compileall -q /opt/openvla-step1 \
    && python3 -c 'import timm, torch, transformers, vllm' \
    && /opt/openvla-stage/bin/python -c 'import datasets' \
    && /opt/openvla-reference/bin/python -c \
        'import accelerate, timm, tokenizers, torch, transformers'

ENV VLLM_VALIDATION_BUILD_URL=${VLLM_VALIDATION_BUILD_URL} \
    VLLM_VALIDATION_COMMIT=${VLLM_VALIDATION_COMMIT}

LABEL org.opencontainers.image.revision=${VLLM_VALIDATION_COMMIT} \
      org.opencontainers.image.url=${VLLM_VALIDATION_BUILD_URL} \
      ai.vllm.validation=openvla-step1

ENTRYPOINT []
CMD []
