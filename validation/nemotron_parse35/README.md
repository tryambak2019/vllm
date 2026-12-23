# Nemotron Parse 3.5 GPU validation harness

This fork-only harness validates Parse 3.5 device-side normalization without
spending GPU time on compilation or downloads. It is validation infrastructure,
not part of the upstream product PR.

## Grounded configuration

- Runtime: the immutable image and source commit in `runtime-image.json`.
- Harness: the clean local commit and SHA-256 of the archived harness tree.
- Model: `nvidia/Nemotron-3.5-Parse` at
  `c06ae3d0360b0c7ad02dd2c8ca678eb8d379f423`.
- PPL inputs: all 60 rows of
  `lmms-lab-encoder/llava-bench-in-the-wild` at
  `2c88d835d509b1372066db42ab7799255dbe9da2`.
- PPL prompt: the checkpoint's Parse control prefix followed by the fixed
  question and reference answer. The leading vLLM `<pad>` image placeholder is
  excluded from scoring, matching `generation_ppl_test/ppl_utils.py`.
- vLLM: BF16, eager execution, one sequence at a time, 70% GPU-memory budget,
  `max_model_len=16384`, and exactly one image per request.
- PPL acceptance: flag-on and flag-off process the same 60 image digests and
  token count, generate the same first token for every case, and differ by less
  than 1% in token-weighted prompt PPL. One percent is the existing multimodal
  PPL default in `ppl_utils.py`.
- Reference-PPL acceptance: the pinned Transformers model and both vLLM modes
  score the same tokens and cases, every pair differs by less than 1%, and the
  two vLLM modes retain exact first-token parity. The comparison uses no added
  tokenizer special tokens and excludes the first text token: vLLM can score it
  from its visual-prefix logits, while the checkpoint's HF `forward()` slices
  those logits away. This isolated suite produces the independent constant used
  by the upstream generation-PPL test.
- Output acceptance: the committed generation test compares 100 greedy BF16
  tokens and top-five log probabilities against the pinned Hugging Face model
  for ten copies of `paper-11.png`.
- GPU: exactly one Modal L40S. Startup requires CUDA 13.2, compute capability
  8.9, and at least 44 GiB of binary device memory.

The VQA text is a deterministic numerical-parity workload; its PPL is not a
Parse quality metric. The recorded elapsed times are diagnostic. Publishable
throughput claims require the separate document-batch workload, warmups, and
repeated samples on explicitly named hardware.

## Split build and execution stages

The harness and vLLM runtime have separate provenance. Modal uploads
`modal_app.py` as its entrypoint and copies the four worker scripts explicitly
to `/opt/nemotron-parse35`; none are loaded from an incidental repository copy
inside the runtime image. Harness-only changes therefore run a lightweight
compile, unit, locked-image, and provenance workflow while reusing the runtime
digest in `runtime-image.json`.

When product or runtime inputs change, the GitHub workflow pushes four
independently recoverable targets:

1. dependency `base`;
2. current-source `build` wheel;
3. `test-deps`;
4. the final `test` image.

Each runtime target has a `mode=max` GHCR registry cache, so a later runtime
build imports the last successful layers even on a fresh GitHub-hosted runner.
The final runtime image is published with SBOM and provenance and is imported
into Modal only by its runnable Linux/AMD64 digest. Updating the checked-in
runtime lock is an explicit review step. Model/dataset inputs and results use
separate versioned Modal Volumes, so rerunning a GPU stage does not redownload
inputs.

After pushing the branch and making its GHCR package public:

```bash
validation/nemotron_parse35/run-modal.sh preflight
validation/nemotron_parse35/run-modal.sh stage
# Only after explicit approval for each billed GPU stage:
VLLM_MODAL_GPU_APPROVED=1 \
  validation/nemotron_parse35/run-modal.sh validate-ppl
VLLM_MODAL_GPU_APPROVED=1 \
  validation/nemotron_parse35/run-modal.sh validate-reference-ppl
VLLM_MODAL_GPU_APPROVED=1 \
  validation/nemotron_parse35/run-modal.sh validate-parity
validation/nemotron_parse35/run-modal.sh get-results
```

`preflight`, `stage`, `status`, `wait-image`, and `get-results` do not allocate
a GPU. The launcher refuses a dirty harness, runtime changes after the locked
source commit, a mutable image reference, and GPU execution without the
approval environment variable. Billed GPU runs use Modal's detached mode, so
a local client disconnect does not stop the remote experiment.

## Security, logs, and RCA

GitHub receives no Modal credential. The workflow has only read-only contents
and package-write permissions, checks out without persisted credentials, and
pins third-party actions by commit. Modal authentication stays in the local
profile. Public inputs are downloaded only by the CPU staging function from
content-addressed revisions. GPU functions execute offline with network access
blocked and token-like environment variables removed before child processes
start. The networked staging function only downloads and hashes files;
checkpoint Python is first imported by a separate network-blocked CPU verifier.
Executable checkpoint modules, all 60 images, the case manifest, and the
generation asset are rehashed before a GPU allocation.

Every GPU run writes a unique directory to the private results Volume:

- `config.json`: immutable image, runtime source, harness, input, and GPU
  identities;
- bounded, redacted private per-stage logs capped at 20 MiB;
- `ppl-false.json` and `ppl-true.json`: PPL, token/sample counts, timings,
  versions, effective flag, and generated-token evidence;
- `comparison.json`: exact comparability checks and the 1% decision;
- `summary.json`: authoritative status and structured subprocess metadata;
- `rca.json` on failure: phase, classification, safe execution fields, and
  concrete checks;
- `manifest.json`: byte size and SHA-256 digest for every run artifact.

Arbitrary subprocess tails are never copied into `summary.json` or `rca.json`.
RCA distinguishes GPU OOM, timeout, storage exhaustion, offline artifact
absence, checkpoint loading, staged-input integrity, flag plumbing,
prompt-logprob contract, numerical/output mismatch, and generic execution
failure. Raw private logs, GPU UUIDs, billing details, and local filesystem
paths should not be pasted into an upstream PR.
