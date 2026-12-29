# GCP Spot validation

The GCP option runs the same pinned scorer and phase runner as the Modal option.
It uses a `g4-standard-192` Spot VM: four RTX PRO 6000 Blackwell Server GPUs,
96 GiB each, and tensor parallel size four. The 112B FP16 weights alone need
about 224 GB, so two 96 GiB GPUs cannot hold them. The G4 image is built for
SM 12.0 from the same pinned vLLM product commit as the B300 image. The G4
workflow uses separately named `base`, `build`, `test-deps`, and final image
checkpoints, so a failed build can reuse completed stages. See Google's
[G4 specifications](https://docs.cloud.google.com/compute/docs/accelerator-optimized-machines),
[GPU locations](https://docs.cloud.google.com/compute/docs/regions-zones/gpu-regions-zones),
and NVIDIA's [compute capability table](https://developer.nvidia.com/cuda/gpus).

## Prerequisites

- Choose a zone with full G4 GPUs, such as `us-central1-b`, and confirm
  `g4-standard-192` Spot quota and capacity. Listing a machine type in a zone
  does not guarantee a Spot allocation.
- Use an existing subnet with external IPv4 access. The launcher defaults to the
  `default` subnet and creates temporary firewall rules for each public-IP VM.
  Set `GCP_SSH_CIDR` to the public IPv4 address of the machine running `gcloud`,
  followed by `/32`. The operator needs OS Admin Login (for `sudo`), Compute
  instance and firewall permissions. See [OS Login](https://docs.cloud.google.com/compute/docs/oslogin/set-up-oslogin)
  and [VPC firewall rules](https://docs.cloud.google.com/firewall/docs/firewalls).
- Create a dedicated CPU staging service account with
  `roles/secretmanager.secretAccessor` **on only the Hugging Face secret**.
  The G4 Spot VM has no service account. Grant the operator the ability to
  attach that staging account to the CPU VM. Google recommends
  [user-managed service accounts with narrow roles](https://docs.cloud.google.com/compute/docs/access/create-enable-service-accounts-for-instances)
  and [secret-level IAM](https://docs.cloud.google.com/secret-manager/docs/best-practices).
- Make the GHCR validation package readable without a credential. The GPU
  host pulls the immutable digest before launching an offline container; it
  receives no registry or Hugging Face token.
- The `Build Cohere2 Vision G4 validation image` workflow starts on a push
  that changes its workflow file or GCP harness code on this validation branch.
  GitHub requires a workflow file on the default branch for manual dispatch,
  so this branch-only workflow uses the push trigger. It builds the exact
  product commit for CUDA 13.2 and SM 12.0. Download its
  `image-provenance.json` artifact. The launcher checks the image digest,
  product commit, architecture, workflow URL, and scorer/runner/launcher hashes.

## Stage without a GPU

Set the project, zone, operator IPv4 address, disk name, staging account, secret
name, and immutable image. Set `GCP_SUBNET` only when not using the `default`
subnet. The CLI needs `gcloud`, `jq`, and `shasum` locally.

```bash
export GCP_PROJECT_ID=YOUR_PROJECT
export GCP_ZONE=us-central1-b
export GCP_SSH_CIDR=YOUR_PUBLIC_IPV4/32
export GCP_VALIDATION_DISK=cohere-vision-validation
export GCP_STAGE_SERVICE_ACCOUNT=cohere-stage@YOUR_PROJECT.iam.gserviceaccount.com
export GCP_HF_SECRET=YOUR_HF_TOKEN_SECRET
export VLLM_PROVENANCE=/path/to/g4-image-provenance.json
export VLLM_IMAGE="$(jq -r .image "$VLLM_PROVENANCE")"
validation/cohere2_vision/run-gcp-production.sh stage
```

`stage` creates one 500 GB Hyperdisk Balanced volume and a temporary N4 CPU
VM with an ephemeral public IP. It downloads the gated checkpoint and pinned dataset, checks the same
60 prompts and 8192-token limit as Modal, writes a staging marker, and deletes
the CPU VM. The token comes from Secret Manager to a temporary RAM file and
is mounted read-only into the staging container. The disk survives VM deletion.
G4 requires Hyperdisk for its boot disk; a shared data Hyperdisk also survives
Spot preemption. See [G4 disk support](https://docs.cloud.google.com/compute/docs/accelerator-optimized-machines)
and [disk attachment rules](https://docs.cloud.google.com/compute/docs/disks/attach-disks).

## Run after approval

The first-stage run loads the full checkpoint for normalization off and on,
performs the same image inference, and continues to one-image PPL smoke scoring
when inference succeeds. `inference` stops after the two image results. The
later full 60-image PPL run remains gated separately.

```bash
VLLM_GCP_GPU_APPROVED=1 \
  validation/cohere2_vision/run-gcp-production.sh inference-smoke
validation/cohere2_vision/run-gcp-production.sh results /path/to/results

VLLM_GCP_GPU_APPROVED=1 VLLM_PPL_REVIEWER_REQUESTED=1 \
  validation/cohere2_vision/run-gcp-production.sh ppl-full
```

The launcher only creates a GPU VM with `--provisioning-model=SPOT`. All three
temporary VM types have a six-hour maximum run duration and automatic deletion;
the GPU VM also has a 120-second preemption notice. Before VM creation, the
launcher creates uniquely named firewall rules that deny ingress to the VM tag
except SSH from `GCP_SSH_CIDR`. It deletes the VM first and then its firewall
rules after every attempt, including failed runs. If it cannot verify VM
deletion, it keeps the rules and reports the failure. The validation Hyperdisk
has `auto-delete=no`.
Each run pulls the pinned image, checks all four GPU capabilities and memory,
and runs the scorer with container network disabled. The VM is deleted when
the command returns; a retry reattaches the same disk and skips completed
per-image outputs. [Spot VMs can be preempted at any time](https://docs.cloud.google.com/compute/docs/instances/spot),
so a partial phase may need rerunning. The disk is zonal; recovery in another
zone requires a snapshot or copy. A client crash can leave the VM and its
firewall rules behind; check for `cohere-` resources after such a crash and
delete an orphaned rule only after its VM is gone. If your public IP changes,
update `GCP_SSH_CIDR` before the next attempt.

## Logs, RCA, and cost

The same runner caps each phase log at 20 MiB, keeps 80 bounded log chunks,
commits resumable per-image JSON, and writes `<mode>-summary.json` with GPU
identities, elapsed time, return code, and failure classification. GCP also writes
`gcp-attempts/<timestamp>.txt`, GPU inventory, preflight output, and a console
log on the data disk. A start record without an end record indicates abrupt VM
termination;
inspect Compute Engine operation and Spot preemption logs to distinguish
preemption from host or operator termination. Stage output is in
`gcp-stage.log`. The `results` command uses a temporary CPU VM to retrieve
these files after the GPU VM has been deleted.

As of December 2026, Google lists `g4-standard-192` at **$9/hour Spot** in
Iowa; Spot prices change. A 500 GB standalone Hyperdisk Balanced volume costs
about **$40/month for capacity**, plus provisioned throughput and IOPS above
the included baseline. Temporary CPU and boot disk time, public IPs, and data
transfer add to the bill; VPC firewall rules are free. See [G4 pricing](https://cloud.google.com/products/compute/pricing/accelerator-optimized),
[IP pricing](https://cloud.google.com/vpc/network-pricing),
[firewall pricing](https://cloud.google.com/firewall/pricing),
and [Hyperdisk pricing](https://cloud.google.com/products/block-storage).
Delete the validation disk when its checkpoint and results are no longer needed:
`gcloud compute disks delete "$GCP_VALIDATION_DISK" --zone="$GCP_ZONE"`.
