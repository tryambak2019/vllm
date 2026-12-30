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
The `content-hw` suite uses the first pinned dataset image as one deterministic
32-by-128 captured canvas with 17-by-65 content. It passes `content_hw` per
request to both vLLM normalization modes and checks the canvas fingerprint,
content dimensions, scored token count, greedy first token, and prompt PPL.
This checks the captured-input path; it does not replace the 60-case PPL suite
or compare against the Transformers reference.
The default is `g4-standard-48` (one 96 GB RTX PRO 6000) in `us-central1-b`.
The alternative `a100-80gb` uses `a2-ultragpu-1g`. G4 needs a
`hyperdisk-balanced` boot disk; A2 Ultra uses `pd-balanced` and needs Local SSD
discard enabled with a 45-minute stop limit. Both runs check for one CUDA
device and at least 44 GiB of device memory.
The A100 default zone in `us-central1` is `us-central1-c`.

The read-only `quota` mode checks the selected GPU's regional Spot quota and
available `GPUS_ALL_REGIONS` quota before image or firewall setup. This runner
requires one GPU in each scope; a regional limit of one does not permit a VM
while the global limit is zero or already fully used. `preflight` and `create`
apply the same gate. A quota pass does not guarantee Spot capacity. For this
one-GPU workload, staging stays on the GPU VM under its 45-minute run limit;
the four-GPU Cohere harness's separate CPU staging disk is not required here.

The Modal `runtime-image.json` records CUDA architecture 8.9 and is rejected
for GCP. The GCP runner requires a separate `gcp-runtime-image.json` with
`image` (immutable `@sha256` reference), `source_commit` (full 40-character
commit), and `cuda_architecture` (`12.0` for G4 or `8.0` for A100). The
workflow's `cuda_architecture` dispatch input builds an architecture-specific
digest and records these fields in `image-provenance.json`. Copy the verified
fields into the local, ignored GCP lock after reviewing the build. The source
commit must be an ancestor of this harness branch and include the PR fix being
validated.
The precompiled extension payload and device compatibility still require a
live GPU smoke check; a successful CPU image build alone cannot prove them.

The default `--network-mode public` gives the VM an ephemeral external IPv4
address so it can download signed packages, the public GHCR image, and pinned
Hugging Face inputs without Cloud NAT. The address is released when a Spot VM
stops or is deleted. `--network-mode private` instead uses no external IP and
requires Cloud NAT on the chosen subnet. Neither mode attaches a service
account. SSH and SCP force IAP tunneling.

For public mode, create two firewall rules on the VM's VPC before preflight:

```bash
gcloud compute firewall-rules create parse35-allow-iap-ssh \
  --project=PROJECT_ID --network=default --direction=INGRESS \
  --priority=900 --action=allow --rules=tcp:22 \
  --source-ranges=35.235.240.0/20 --target-tags=parse35-iap-only
gcloud compute firewall-rules create parse35-deny-other-ingress \
  --project=PROJECT_ID --network=default --direction=INGRESS \
  --priority=1000 --action=deny --rules=all \
  --source-ranges=0.0.0.0/0 --target-tags=parse35-iap-only
```

The allow rule outranks the deny rule, which outranks the default network's
broad SSH and RDP rules. The preflight validates both rules and their VPC.
Audit any higher-priority project firewall policy before creating a VM. Keep
the rules for future validation VMs, or remove them after the VM is deleted.

The Deep Learning VM image family is resolved to an exact image name. The
guest installs Docker from Ubuntu and NVIDIA Container Toolkit 1.20.3-1 from
NVIDIA's signed repository. Staging is networked. PPL workers run with Docker
networking disabled and Hugging Face offline flags. The boot disk is 200 GB.
The guest checks that the NVIDIA driver supports CUDA 13, records setup output
and attempt status, and writes bounded, redacted phase logs with structured
summaries and failure classifications. The launcher fetches results after each
stage and run, including failed attempts while the VM is reachable. Staging
records hashes of the downloaded model files; a run rechecks them and the 60
image hashes before loading checkpoint code.

The image build uses CPU GitHub runners. After the reviewed validation branch
is pushed, dispatch the existing workflow with `rebuild_runtime=true` and
`cuda_architecture=12.0` for G4, or `8.0` for A100. Check its CPU inventory,
test collection, provenance artifact, and runnable Linux/AMD64 digest. The
workflow does not automatically rebuild the runtime on a branch push.

```bash
bash validation/nemotron_parse35/run-gcp.sh plan --project PROJECT_ID
bash validation/nemotron_parse35/run-gcp.sh quota --project PROJECT_ID
# Keep the reviewed gcp-runtime-image.json local; it is Git ignored.
bash validation/nemotron_parse35/run-gcp.sh preflight --project PROJECT_ID
# Only after fresh approval for billed GPU allocation:
VLLM_GCP_GPU_APPROVED=1 bash validation/nemotron_parse35/run-gcp.sh create \
  --project PROJECT_ID --region us-central1 --gpu-type rtx-pro-6000
VLLM_GCP_GPU_APPROVED=1 bash validation/nemotron_parse35/run-gcp.sh stage \
  --project PROJECT_ID
VLLM_GCP_GPU_APPROVED=1 bash validation/nemotron_parse35/run-gcp.sh run \
  --project PROJECT_ID --suite content-hw
bash validation/nemotron_parse35/run-gcp.sh fetch --project PROJECT_ID
bash validation/nemotron_parse35/run-gcp.sh delete --project PROJECT_ID
```

Use the same region, zone, GPU type, and VM name for every command. `plan` and
`preflight` and `quota` allocate no GPU. Preflight checks both GPU quotas,
machine type, image, subnet, and the public firewall pair or private regional
NAT. Confirm NAT subnet coverage for private mode and IAP IAM in the project
before creation. The launcher rejects a runtime image whose
source predates changes under `vllm/` or the committed generation test. The
existing Modal image lock does **not** contain the later local `content_hw` fix.
Rebuild and review the immutable GCP image and lock before treating a GCP run
as validation of that fix. This runner covers PPL,
reference PPL, and targeted captured-content parity; Modal remains the
generation parity runner.

Each stage or run writes `config.json`, bounded private phase logs,
`summary.json`, a file digest manifest, and `rca.json` on failure. Runs also
write worker JSON and `comparison.json` on success. The `serial` mode retrieves
boot output for infrastructure RCA; keep phase logs and serial output private.
Spot preemption stops the VM. Its boot disk retains results but keeps accruing
charges until the VM is deleted. If the VM stops before automatic fetch, its
results require a recovery plan; `start` requires renewed GPU approval. Results
default outside the Git worktree. Do not upload local results or cloud account
details to the public repository or workflow artifacts.

Configuration sources: [Google GPU machine types](https://docs.cloud.google.com/compute/docs/accelerator-optimized-machines),
[GPU zones](https://docs.cloud.google.com/compute/docs/regions-zones/gpu-regions-zones),
[Spot VM creation](https://docs.cloud.google.com/compute/docs/instances/create-use-spot),
[VM run-time limits](https://docs.cloud.google.com/compute/docs/instances/limit-vm-runtime),
[Deep Learning VM images](https://docs.cloud.google.com/deep-learning-vm/docs/images),
[NVIDIA Container Toolkit installation](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html),
[Spot pricing](https://cloud.google.com/spot-vms/pricing),
[GPU quotas](https://docs.cloud.google.com/compute/resource-usage),
[IAP SSH firewall setup](https://docs.cloud.google.com/iap/docs/using-tcp-forwarding),
and [external IP pricing](https://cloud.google.com/vpc/network-pricing).
