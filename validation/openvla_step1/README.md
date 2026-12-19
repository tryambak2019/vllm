# OpenVLA Step 1 baseline

This harness establishes the pre-change (`mm_device_do_normalize=False`)
OpenVLA PPL and an independent Hugging Face reference before the device-side
normalization implementation is written.

## Grounded configuration

- Source: the exact branch commit built by GitHub Actions.
- Model: `openvla/openvla-7b` at
  `47a0ec7fc4ec123775a391911046cf33cf9ed83f`.
- Dataset: all 60 rows of `lmms-lab-encoder/llava-bench-in-the-wild` at
  `2c88d835d509b1372066db42ab7799255dbe9da2`.
- Metric: the token-weighted prompt PPL algorithm in
  `tests/models/multimodal/generation_ppl_test/ppl_utils.py`. Image placeholder
  tokens are excluded, BF16 is used, and the acceptance threshold is 1%.
- vLLM: eager execution, one sequence at a time, 70% GPU-memory utilization,
  and an explicit `mm_device_do_normalize=False` assertion.
- Reference: OpenVLA's pinned remote code in an isolated Python 3.11 /
  Transformers 4.40.1 environment. It executes only from the already-pinned
  local model snapshot with network access disabled.
- GPU: one Modal `L40S` (48 GiB). The two 7B models run sequentially, never at
  the same time. Each worker has a 50-minute timeout and the whole allocation
  has a two-hour hard limit.

The OpenVLA chat template ignores the assistant answer and formats each
question as `<s>In: What action should the robot take to ...?\nOut:`. The
staging job materializes those exact prompts and PNG digests in `cases.json`,
so both engines consume identical immutable inputs.

## Build and run

The GitHub workflow pushes four restartable checkpoints: dependency base,
current-source wheel, vLLM runtime, and the final validation overlay. Each has
a registry-backed BuildKit cache. The final image is addressed by its runnable
Linux/AMD64 digest before Modal is invoked. The driver pins Modal client 1.7.1
and its regex dependency.

After the branch is pushed and the GHCR package is public:

```bash
validation/openvla_step1/run-modal.sh preflight
validation/openvla_step1/run-modal.sh stage
VLLM_MODAL_GPU_APPROVED=1 validation/openvla_step1/run-modal.sh validate
validation/openvla_step1/run-modal.sh get-results
```

`all` performs the same sequence and retrieves evidence even if validation
fails. `stage`, `preflight`, and `get-results` do not allocate a GPU.

## Evidence and RCA

Every run persists a uniquely named directory containing:

- `config.json`: immutable image, model, dataset, and GPU inventory;
- `vllm.json` and `hf.json`: PPL, token/sample counts, versions, timings, and
  the effective vLLM flag;
- `comparison.json`: relative difference and pass/fail threshold;
- bounded, redacted `vllm.log` and `hf.log` files;
- `summary.json`: machine-readable final status;
- `rca.json`: mismatch hypotheses or categorized execution failure with
  sanitized log tails.

The evidence distinguishes a PPL mismatch from infrastructure failures such
as OOM, timeout, storage exhaustion, or input-integrity errors. A mismatch is
still a useful Step 1 result: it means the pre-existing vLLM/HF gap must be
understood or pinned before the flag-on implementation can use HF as its
acceptance reference.
