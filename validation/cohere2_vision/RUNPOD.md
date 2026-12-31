# Cohere2 Vision validation on Runpod

The PPL image workflow builds the `vllm-base` target from product commit
`1e46d0344ab2c5d07a9b3f6896dbbeb6b8f119bb`, then adds the pinned
`datasets` and `accelerate` versions. The broader `test` image workflow runs
independently. Download the PPL workflow's `image-provenance.json` artifact
and use its `image` field, which is the immutable Linux AMD64 digest. Its
`runtime` field records Python, PyTorch, CUDA, Transformers, vLLM, and PyTorch
CUDA architectures. A prior B300 image built from other revisions does not
satisfy this provenance check.

## Before any Pod

Read the current Secure Cloud B300 stock and CUDA 13.2 compatibility, CPU Pod
stock in the **same** data center, account balance, and that data center's
network volume price. Stock is not a reservation. Budget the B300 at the live
hourly quote plus CPU staging, container disk, and network volume. The launcher
requires an existing network volume in the selected data center and a staged
model/dataset cache. Do not allocate a B300 without explicit approval.

On a CPU Pod attached to the volume at `/validation`, place
`production_stage.py`, `production_ppl.py`, `production_runtime.py`, and
`runpod_worker.py` in `/validation`. Stage with the pinned image, `HF_HOME` set
to `/validation/hf`, `VLLM_IMAGE` set to the same digest, and `HF_TOKEN_FILE`
pointing to a private token file; run `python3 /validation/production_stage.py`.
The staging script writes
`/validation/hf/production-stage.json`. Remove the token file after staging.
Keep `/validation/hf`, `/validation/results`, and `/validation/attempts` on the
network volume. The GPU Pod receives no Hugging Face token and opens no SSH or
application port.

## GPU launch after explicit approval

Run from this directory on a machine with authenticated `runpodctl`:

```sh
export VLLM_PROVENANCE=/absolute/path/to/image-provenance.json
export VLLM_IMAGE=ghcr.io/tryambak2019/vllm-cohere2-vision@sha256:<digest>
export RUNPOD_DATA_CENTER_ID=EU-NL-1
export RUNPOD_NETWORK_VOLUME_ID=<volume-id>
export RUNPOD_LOG_DIR=/absolute/persistent/path/to/runpod-logs
export RUNPOD_MAX_SECONDS=28800
export VLLM_RUNPOD_GPU_APPROVED=1
export VLLM_PPL_REVIEWER_REQUESTED=1
../../.venv/bin/python runpod_launcher.py ppl-smoke
```

The approval flags represent a decision already given by the human; setting
them is not a substitute for approval. Modes are `inference`,
`inference-smoke`, `ppl-smoke`, and `ppl-full`. PPL modes also require the
reviewer-request flag. The launcher checks provenance, volume location, stock,
and the one-GPU Secure Cloud/CUDA 13.2 request before creation. The worker
checks one SM 10.3 B300, at least 250 GiB VRAM, Python 3.14, CUDA arithmetic,
and `sm_103` in PyTorch's architecture list before running the shared scorer.
`ppl-smoke` scores one image in both vLLM modes and Transformers. The existing
PR test covers 60 images on the tiny checkpoint; a one-image production run
answers the initial full-weight question but leaves production-image breadth
unmeasured. If reviewers ask for more coverage, `ppl-full` resumes the same
per-image score files and extends them to 60 images.

The launcher writes Runpod container/system logs to `RUNPOD_LOG_DIR`. The
worker writes `preflight.json` and `attempt.json` under `/validation/attempts`;
the shared harness writes phase logs and summaries under `/validation/results`.
The launcher deletes the Pod after success, failure, or its whole-Pod deadline
(including image pull and startup). It also handles SIGINT and SIGTERM. This
deadline depends on the launcher staying alive; a crashed laptop or lost
connection can leave the Pod billing. If that happens, use the printed Pod name
or ID with `runpodctl pod list --all`, inspect logs, and delete the Pod by ID.
The network volume remains billable until separately deleted.

Non-GPU lifecycle tests: `../../.venv/bin/python test_runpod_launcher.py`.
