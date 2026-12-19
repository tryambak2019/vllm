# syntax=docker/dockerfile:1.27@sha256:4edf897a3ffa55b89f906fc8cc78afdb3f1834cc9c7083565e611a8a7d5fe99e

ARG VLLM_RUNTIME_IMAGE
FROM ${VLLM_RUNTIME_IMAGE} AS openvla-step1

ARG VLLM_VALIDATION_COMMIT
ARG VLLM_VALIDATION_BUILD_URL

USER root

COPY validation/openvla_step1/runtime-requirements.txt /tmp/openvla-runtime.txt
RUN --mount=type=cache,target=/opt/uv/cache \
    uv pip install --system --require-hashes -r /tmp/openvla-runtime.txt

# Isolate OpenVLA's published Transformers 4.40 reference stack from vLLM's
# current runtime. The two stacks share neither Python nor site-packages.
COPY validation/openvla_step1/reference-requirements.txt /tmp/openvla-reference.txt
RUN --mount=type=cache,target=/opt/uv/cache \
    uv python install 3.11.9 \
    && uv venv /opt/openvla-reference --python 3.11.9 \
    && uv pip install --python /opt/openvla-reference/bin/python \
        --require-hashes -r /tmp/openvla-reference.txt

COPY validation/openvla_step1 /opt/openvla-step1
RUN python3 -m compileall -q /opt/openvla-step1 \
    && python3 -c 'import datasets, timm, torch, transformers, vllm' \
    && /opt/openvla-reference/bin/python -c \
        'import accelerate, timm, tokenizers, torch, transformers'

ENV VLLM_VALIDATION_BUILD_URL=${VLLM_VALIDATION_BUILD_URL} \
    VLLM_VALIDATION_COMMIT=${VLLM_VALIDATION_COMMIT}

LABEL org.opencontainers.image.revision=${VLLM_VALIDATION_COMMIT} \
      org.opencontainers.image.url=${VLLM_VALIDATION_BUILD_URL} \
      ai.vllm.validation=openvla-step1

ENTRYPOINT []
CMD []
