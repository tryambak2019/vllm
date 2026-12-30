# Nemotron Parse 3.5 GPU validation harness

This fork-only harness validates Parse 3.5 device-side normalization. GitHub
builds the runtime image; Modal stages inputs on a CPU, while the one-shot GCP
runner stages on its GPU VM. This is validation infrastructure, not part of
the upstream product PR.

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
compile, locked-image, and provenance workflow while reusing the runtime
digest in `runtime-image.json`.

When product or runtime inputs change, dispatch the GitHub runtime build with
the GPU architecture selected explicitly. It pushes four independently
recoverable targets:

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

## GCP Spot runner

`run-gcp.sh` runs the pinned PPL workers in the locked runtime image on one
Compute Engine Spot GPU. `--region`, `--zone`, and `--gpu-type` remain options.
The default is `g4-standard-48` (one 96 GB RTX PRO 6000) in `us-central1-b`;
`a100-80gb` selects `a2-ultragpu-1g` and defaults to `us-central1-c`.
G4 uses a `hyperdisk-balanced` boot disk; A2 Ultra uses `pd-balanced` and
requires Local SSD discard at the 240-minute runtime limit. Both GPU shapes must
expose exactly one CUDA device with at least 44 GiB of device memory.

The read-only `quota` mode checks the selected regional Spot quota and available
`GPUS_ALL_REGIONS` quota. `preflight` also checks the machine, image, subnet,
immutable runtime lock, and operator IPv4 `/32`. A quota pass does not guarantee
Spot capacity, firewall administration permission, or SSH reachability. The
Modal `runtime-image.json` targets compute capability 8.9 and cannot be used
on G4. Keep the GCP-specific `gcp-runtime-image.json` local and Git ignored;
it must pin the reviewed runnable image digest, source commit, and architecture
(`12.0` for G4 or `8.0` for A100).

`execute` is one billed operation. It creates a unique public-IP Spot VM and
two temporary VPC firewall rules scoped to that VM's tag. The priority-1000
deny rule blocks all ingress, including the default network's broad SSH rule;
the priority-900 allow rule admits TCP 22 only from the operator's public IPv4
`/32`. Rules are created before the VM, and the cleanup trap deletes the VM
before removing its rules. SSH and SCP use the VM's public IP directly. The VM
has no service account; scoring runs without container networking. Cloud NAT
and persistent project-wide firewall rules are not needed. Audit any
higher-priority firewall policies before `execute`; the launcher cannot prove
effective ingress policy.

The same VM downloads and hashes the pinned model and dataset, rechecks those
hashes, runs the selected suite, and writes private phase logs and RCA files.
The launcher fetches results on success or failure while the VM is reachable.
On a successful fetch, cleanup deletes the VM and boot disk. If fetch fails,
it deletes the VM but retains the boot disk for recovery; the disk remains
billable until deleted. Google also deletes the VM on Spot preemption or at
the 240-minute limit, while the non-auto-delete boot disk survives. If an API
delete call fails, cleanup keeps the restrictive firewall rules and reports
the VM name. After a hard client termination, inspect and remove any orphan
VM and rules before another run. The time limit bounds running compute time,
not retained disk charges or Spot availability. A separate CPU staging disk
is not used for this smaller one-GPU workload, so each `execute` downloads
inputs again.

The image build runs on GitHub CPU runners. Dispatch the workflow with
`rebuild_runtime=true` and `cuda_architecture=12.0` for G4 or `8.0` for A100.
Review the CPU inventory, test collection, provenance artifact, and runnable
Linux/AMD64 digest before updating the ignored GCP lock.

```bash
bash validation/nemotron_parse35/run-gcp.sh plan --project PROJECT_ID
bash validation/nemotron_parse35/run-gcp.sh quota --project PROJECT_ID
# Use the actual operator public IPv4/32; never commit it.
GCP_SSH_CIDR=OPERATOR_IPV4/32 \
  bash validation/nemotron_parse35/run-gcp.sh preflight --project PROJECT_ID
# Only after explicit approval for the billed GPU operation:
GCP_SSH_CIDR=OPERATOR_IPV4/32 VLLM_GCP_GPU_APPROVED=1 \
  bash validation/nemotron_parse35/run-gcp.sh execute \
  --project PROJECT_ID --region us-central1 --gpu-type rtx-pro-6000 \
  --suite reference-ppl
```

The `content-hw` suite checks one captured 32-by-128 canvas with 17-by-65
content against both normalization modes. It checks the canvas fingerprint,
content dimensions, scored token count, first token, and prompt PPL. It does
not replace the 60-case PPL suite or the Transformers reference.
`reference-ppl` scores the same 60 cases with both vLLM modes and the pinned
Transformers checkpoint. The committed LLM test supplies generation coverage.
The GCP runner does not reproduce the separate Modal generation parity suite.

Keep phase logs, serial output, cloud account details, and result files private.
The guest records `config.json`, bounded redacted phase logs, `summary.json`,
`rca.json` on failure, worker JSON, `comparison.json` on success, and a SHA-256
artifact manifest. A CPU image build and dry-run launcher tests do not establish
GPU compatibility or PPL parity.

Configuration sources: [Google GPU machine types](https://docs.cloud.google.com/compute/docs/accelerator-optimized-machines),
[GPU zones](https://docs.cloud.google.com/compute/docs/regions-zones/gpu-regions-zones),
[Spot VM creation](https://docs.cloud.google.com/compute/docs/instances/create-use-spot),
[VM run-time limits](https://docs.cloud.google.com/compute/docs/instances/limit-vm-runtime),
[Deep Learning VM images](https://docs.cloud.google.com/deep-learning-vm/docs/images),
[NVIDIA Container Toolkit installation](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html),
[Spot pricing](https://cloud.google.com/spot-vms/pricing),
[GPU quotas](https://docs.cloud.google.com/compute/resource-usage),
[VPC firewall rules](https://docs.cloud.google.com/firewall/docs/firewalls),
and [external IP pricing](https://cloud.google.com/vpc/network-pricing).
