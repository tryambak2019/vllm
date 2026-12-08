# Runtime GPU memory validation environment

This directory provides reproducible infrastructure for testing runtime GPU
memory commitment and ownership accounting. It does not implement that
accounting and it does not allocate a GPU by itself.

The current-main duplicate and design audit is in
[`ownership_gap_audit.md`](ownership_gap_audit.md). Its conclusion is to pause
the broad implementation and coordinate a narrower, read-only reporting scope
with the owners of existing memory-accounting and sleep-lifecycle work.

## Assumptions

- The baseline is the merge base of the candidate branch and `upstream/main`.
- Baseline and candidate use the same installed vLLM wheel, CUDA libraries,
  Python dependencies, and native extensions.
- Candidate changes are Python-only. The harness fails closed for any other
  changed path; such a change needs a separately built candidate image.
- Modal volumes are private, trusted storage. vLLM compile caches can contain
  executable artifacts and must not be shared with untrusted users.
- Model downloads use a shared volume, while compilation/autotuning caches are
  namespaced by baseline/candidate and cold/warm experiment identity.

## Build the image on GitHub

Pushing harness changes to `runtime-memory-commitment-report` builds against
the branch's merge base with `vllm-project/vllm@main`. Once the workflow exists
on the repository's default branch, a manual run instead requires the audited
baseline commit as `source_ref`; branch names and abbreviated hashes are
rejected. The workflow checks out the harness and upstream baseline separately,
builds the baseline's `docker/Dockerfile` stages as separately pushed
checkpoints, assembles the smaller `vllm-base` runtime target, then adds only
the validation helper and build identity from this branch. The default build
compiles only SM120. Every successful dependency, CUDA, Rust, EP-extension,
wheel, and runtime checkpoint has its own GHCR registry cache, so a later-stage
failure resumes after the last completed step.

Copy the digest-pinned image reference from the workflow summary. Modal must be
able to read the GHCR package, so make the package public or configure registry
access before attempting a GPU allocation. A tag alone is intentionally
rejected by the harness.

## Local and non-GPU setup

```bash
tools/runtime_memory_accounting/run_modal.sh check
tools/runtime_memory_accounting/run_modal.sh init
MODAL_IMAGE='ghcr.io/OWNER/IMAGE@sha256:DIGEST' \
  tools/runtime_memory_accounting/run_modal.sh verify-image
```

`check` is entirely local. `init` authenticates to Modal and creates three
persistent volumes, but does not request a GPU. `verify-image` pulls the image
into a CPU-only Modal container and checks its baseline commit and installed
wheel before any GPU is requested.

## GPU execution (requires a separate explicit approval)

GPU modes have a second, fail-closed authorization gate. After the operator has
explicitly approved GPU spending, set the digest-pinned image and authorization
token for that invocation:

```bash
export MODAL_IMAGE='ghcr.io/OWNER/vllm-runtime-memory-validation@sha256:DIGEST'
export MODAL_GPU_AUTHORIZATION=approved-by-user
tools/runtime_memory_accounting/run_modal.sh probe
tools/runtime_memory_accounting/run_modal.sh run-baseline -- COMMAND ARGUMENTS
tools/runtime_memory_accounting/run_modal.sh run-candidate -- COMMAND ARGUMENTS
```

The default target is one RTX PRO 6000 (`compute_capability=12.0`). Override
`MODAL_GPU`, `MODAL_EXPECTED_GPU_NAME`, and
`MODAL_EXPECTED_COMPUTE_CAPABILITY` together for another GPU class.

Cold runs receive a unique empty compile-cache namespace. For intentional
reuse, set `RUNTIME_MEMORY_CACHE_MODE=warm` and a stable,
shell-safe `RUNTIME_MEMORY_CACHE_KEY`. Baseline and candidate still receive
separate subdirectories so one cannot consume the other's executable cache.
Each run writes an identity/GPU manifest under `RESULTS_DIR`; the command should
write its measurements there as well.

Download results without allocating a GPU:

```bash
tools/runtime_memory_accounting/run_modal.sh get-results
```
