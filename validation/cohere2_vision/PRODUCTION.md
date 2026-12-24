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
dataset into a persistent private volume. Download the successful workflow's
`cohere2-vision-image-<harness-commit>` artifact from the fork. Its
`image-provenance.json` must identify the pinned product commit and the exact
fork image digest before the staging function receives `HF_TOKEN`. The Modal
app and scorer are mounted from this checkout, so a harness-only change can use
the already built product image without rebuilding it.

```bash
export VLLM_PROVENANCE=/path/to/image-provenance.json
export VLLM_IMAGE="$(jq -r .image "$VLLM_PROVENANCE")"
validation/cohere2_vision/run-production.sh stage
```

The stage checks the pinned 60-row dataset and processor, expands every image
prompt on CPU, and rejects any prompt over the configured 8192-token context.
It records the maximum processed prompt length in the staging marker. The
runtime checks B300 compute capability 10.3, at least 250 GiB of memory, and
CUDA 13.1 or newer before model loading. The image is built for CUDA 13.2 and
SM 10.3. The [NVIDIA GPU table](https://developer.nvidia.com/cuda/gpus),
[Modal GPU guide](https://modal.com/docs/guide/gpu), and
[Cohere model card](https://huggingface.co/CohereLabs/command-a-vision-07-2025)
describe these hardware and visual token requirements.

The first GPU stage loads the full 112B checkpoint twice and runs the same
first dataset image and user question with normalization off, then on. It
generates up to 32 tokens per variant and records both input hashes, generated
tokens, text, load time, and elapsed time. It does not calculate PPL or load a
Transformers reference model. After explicit GPU approval, run:

```bash
VLLM_MODAL_GPU_APPROVED=1 validation/cohere2_vision/run-production.sh inference
validation/cohere2_vision/run-production.sh results /path/to/results
```

Only after a reviewer requests PPL, run either of these separately:

```bash
VLLM_MODAL_GPU_APPROVED=1 VLLM_PPL_REVIEWER_REQUESTED=1 \
  validation/cohere2_vision/run-production.sh ppl-smoke
VLLM_MODAL_GPU_APPROVED=1 VLLM_PPL_REVIEWER_REQUESTED=1 \
  validation/cohere2_vision/run-production.sh ppl-full
```

PPL smoke scores the first image; PPL full scores all 60. Each phase writes
per-image results to a persistent Modal volume. A later run can continue from
completed images. A run ID hashes the image digest, product and input
revisions, scoring code, and context setting, so a changed build cannot reuse
stale scores. The phases are vLLM with normalization on and off,
and the Transformers reference. A final phase checks both vLLM PPL values
against the reference with the existing 1% tolerance.

GPU allocation is gated by `VLLM_MODAL_GPU_APPROVED=1`. Staging requires no GPU.
The GPU function has no Hugging Face secret and its network is blocked. Each
phase writes a log capped at 20 MiB, a rolling tail, and resumable per-image
scores to the private results volume. The function commits progress about once
per minute and writes `<mode>-summary.json` with elapsed time, return code,
timeout flag, GPU identity, and failure classification. A failure points to
that summary for root cause analysis. Keep only one run active against this
results volume: [Modal Volumes](https://modal.com/docs/guide/volumes) use
last-write-wins semantics for concurrent writes.
