# syntax=docker/dockerfile:1.7

ARG BASE_IMAGE
FROM ${BASE_IMAGE}

ARG VLLM_BUILD_COMMIT
ARG VLLM_BUILD_URL

ENV VLLM_BUILD_COMMIT=${VLLM_BUILD_COMMIT} \
    VLLM_BUILD_URL=${VLLM_BUILD_URL}

COPY tools/runtime_memory_accounting/prepare_python_overlay.sh \
    /opt/vllm-runtime-memory/prepare_python_overlay.sh

RUN chmod 0555 /opt/vllm-runtime-memory/prepare_python_overlay.sh \
    && printf 'VLLM_BUILD_COMMIT=%s\nVLLM_BUILD_URL=%s\n' \
        "$VLLM_BUILD_COMMIT" "$VLLM_BUILD_URL" \
        > /opt/vllm-runtime-memory/image.env

WORKDIR /workspace
ENTRYPOINT []
CMD ["bash"]
