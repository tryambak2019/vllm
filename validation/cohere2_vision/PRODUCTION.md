# Production Cohere2 Vision validation

This branch validates product commit `1e46d0344ab2c5d07a9b3f6896dbbeb6b8f119bb`
with `CohereLabs/command-a-vision-07-2025`. The existing L4 harness remains
available for the tiny checkpoint.

The GitHub Actions workflow builds and pushes the `base`, `build`, `test-deps`,
and final `test` Docker targets. Each target has its own GHCR cache and stage
tag. A later build imports completed stages. The final image artifact contains
the runnable AMD64 digest to use as `VLLM_IMAGE`.

Create a Modal secret named `huggingface` containing `HF_TOKEN` with access to
the gated checkpoint. The CPU staging function downloads the pinned model and
dataset into a persistent private volume. Set `VLLM_IMAGE` to the digest from
the workflow artifact, then run:

```bash
validation/cohere2_vision/run-production.sh stage
VLLM_MODAL_GPU_APPROVED=1 validation/cohere2_vision/run-production.sh smoke
VLLM_MODAL_GPU_APPROVED=1 validation/cohere2_vision/run-production.sh full
validation/cohere2_vision/run-production.sh results /path/to/results
```

Both GPU modes use one B300 and the same scoring implementation. Smoke scores
the first image. Full scores all 60. Each phase writes per-image results to a
persistent Modal volume, allowing a later run to continue from completed
images. The phases are vLLM with normalization on, vLLM with normalization off,
and the Transformers reference. A final phase checks both vLLM PPL values
against the reference with the existing 1% tolerance.

GPU allocation is gated by `VLLM_MODAL_GPU_APPROVED=1`. Staging requires no GPU.
