# Production Cohere2 Vision validation

This branch validates product commit `1e46d0344ab2c5d07a9b3f6896dbbeb6b8f119bb`
with `CohereLabs/command-a-vision-07-2025`. The existing L4 harness remains
available for the tiny checkpoint.

The shared scorer, staging checks, phase logs, resume state, and RCA summary
also run on a four-GPU GCP Spot VM. See [GCP.md](GCP.md) for provisioning,
security, cost, and the GCP commands.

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

The first GPU run loads the full 112B checkpoint with normalization off, runs
the first dataset image and user question, then scores that image's PPL smoke
case using the already loaded model. It repeats both steps with normalization
on. If a smoke score fails after its inference result was saved, the runner
still attempts inference with the other setting. It checks that the two
inference inputs match and loads the Transformers reference only when both
smoke scores succeeded. Each completed variant is saved, so a retry skips it.
Full 60-image PPL remains separate. After explicit GPU approval, run:

```bash
VLLM_MODAL_GPU_APPROVED=1 \
  validation/cohere2_vision/run-production.sh inference-smoke
validation/cohere2_vision/run-production.sh results /path/to/results
```

If only image inference is wanted, `inference` stops after both variants and
does not compute PPL. After a reviewer requests full PPL, run it separately:

```bash
VLLM_MODAL_GPU_APPROVED=1 VLLM_PPL_REVIEWER_REQUESTED=1 \
  validation/cohere2_vision/run-production.sh ppl-full
```

PPL full scores all 60. Each phase writes per-image results to a persistent
Modal volume. A later run can continue from completed images. A run ID hashes
the image digest, product and input revisions, scoring code, and context
setting, so a changed build cannot reuse stale scores. The phases are vLLM
with normalization on and off,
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
