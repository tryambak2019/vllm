# Cohere2 Vision GPU validation harness

This fork-only harness validates product commit
`731fee0e0ee29f3983bedf8c6bc69c7119336d17`. It does not belong in the
upstream product PR.

## Grounded configuration

- Exact test: `test_cohere2_vision.py`, collected as two cases for
  `mm_device_do_normalize=True` and `False`.
- Model: `hf-tiny-v2/tiny-random-Cohere2VisionForConditionalGeneration` at
  `ca5be3c9df07de3d3df3b5b016e11ee5f03e3591`.
- Dataset: all 60 rows of `lmms-lab-encoder/llava-bench-in-the-wild` at
  `2c88d835d509b1372066db42ab7799255dbe9da2`.
- Acceptance: each vLLM PPL must be within the committed 1% relative tolerance
  of the Hugging Face reference. The pytest return code is authoritative.
- Runtime: one Modal L4, CUDA architecture 8.9, one sequence at a time, 70%
  GPU-memory utilization, and `max_model_len=1280`, as set by the committed test.
- CPU staging loads config, model weights, processor, and tokenizer from the
  pinned commit with networking disabled. It also resolves all 60 dataset rows.
- GPU startup requires an NVIDIA L4, CUDA 13.2, compute capability 8.9, and at
  least 22 GiB of device memory before pytest starts.

These constraints follow the
[Transformers offline-loading contract](https://huggingface.co/docs/transformers/main/installation#offline-mode),
[Modal CUDA guidance](https://modal.com/docs/guide/cuda), and
[NVIDIA L4 specification](https://www.nvidia.com/en-us/data-center/l4/).

GitHub Actions builds `base`, `build`, `test-deps`, and `test` checkpoints with
separate registry caches. The product checkout is pinned independently of this
harness, so edits to logging or orchestration reuse all product layers. The
final image has an SBOM, build provenance, and a runnable AMD64 digest artifact.

## Security and execution

No Modal credential or registry credential is accepted by the workflow. Make
the fork's GHCR package anonymously readable, then Modal imports the immutable
public digest with `Image.from_registry`. Modal authentication stays in the
operator's local profile. Worker subprocesses receive a filtered environment
with token-like variables removed; the GPU run is network-blocked.

```bash
validation/cohere2_vision/run-modal.sh preflight
validation/cohere2_vision/run-modal.sh stage
# Run only after the operator explicitly approves one L4 allocation:
VLLM_MODAL_GPU_APPROVED=1 validation/cohere2_vision/run-modal.sh validate
validation/cohere2_vision/run-modal.sh get-results
```

`preflight`, `stage`, and `get-results` never allocate a GPU. The launcher
refuses mutable image tags and any GPU type other than L4.

## Logs, evidence, and RCA

Each GPU invocation writes a unique result directory to a private Modal Volume:

- `config.json`: immutable image, revisions, exact command, package versions,
  CUDA version, and GPU identity;
- `pytest.log`: raw combined output, redacted and capped at 20 MiB;
- `summary.json`: authoritative return code, elapsed time, truncation state,
  sanitized tail, and parsed PPL reports;
- `rca.json` on failure: OOM, timeout, storage, missing staged input, PPL
  mismatch, or generic execution classification with concrete next checks.

The harness fails closed on a mutable image, stale staging marker, missing
public registry access, test collection drift, nonzero pytest result, or
timeout. Evidence intended for a PR should contain only the minimal test result
and immutable public revisions—not local paths, billing data, GPU UUIDs, or raw
private logs.
