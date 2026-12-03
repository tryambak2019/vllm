#!/usr/bin/env bash
# Benchmark forced fused and reconstruct paths for PR #67794.

set -euo pipefail

readonly pr_sha='f56fb3cd6691398bd0520d02fe1b51fad068d1c2'
readonly benchmark='/opt/bench/benchmark_gptq_cutoff.py'
readonly run_id="${RESULT_RUN_ID:-cutoff-prebuilt-$(date -u +%Y%m%dT%H%M%SZ)}"
readonly result_root="$RESULTS_DIR/$run_id"
readonly variants='/opt/vllm-variants'
readonly extension_relpath="$(cat "$variants/extension-path")"
readonly extension_name="$(basename "$extension_relpath")"
readonly active_extension="/workspace/vllm/$extension_relpath"
readonly rate_per_second='0.00119368'

mkdir -p "$result_root"
run_start=$(date +%s)

cleanup() {
  local exit_code=$?
  if [[ -n ${monitor_pid:-} ]]; then
    kill "$monitor_pid" 2>/dev/null || true
    wait "$monitor_pid" 2>/dev/null || true
  fi
  sync
  exit "$exit_code"
}
trap cleanup EXIT

while true; do
  printf '%s,' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  nvidia-smi \
    --query-gpu=power.draw,power.limit,pstate,clocks.current.sm,clocks.max.sm,temperature.gpu \
    --format=csv,noheader,nounits
  sleep 1
done >"$result_root/gpu-telemetry.csv" &
monitor_pid=$!

run_variant() {
  local label=$1
  local variant=$2
  local extension_sha256

  cp "$variants/$variant/$extension_name" "$active_extension"
  extension_sha256=$(sha256sum "$active_extension" | cut -d' ' -f1)
  .venv/bin/python -P "$benchmark" \
    --label "$label" \
    --variant "$variant" \
    --commit "$pr_sha" \
    --extension-sha256 "$extension_sha256" \
    --output "$result_root/$label.json"
}

cd /workspace/vllm
run_variant fused-a fused
run_variant reconstruct reconstruct
run_variant fused-b fused

run_end=$(date +%s)
elapsed=$((run_end - run_start))
estimated_cost=$(awk -v seconds="$elapsed" -v rate="$rate_per_second" \
  'BEGIN { printf "%.4f", seconds * rate }')
printf '{"elapsed_seconds":%d,"estimated_modal_cost_usd":%s,"rate_usd_per_second":%s}\n' \
  "$elapsed" "$estimated_cost" "$rate_per_second" \
  >"$result_root/cost.json"
printf 'Results: %s\nElapsed: %s seconds\nEstimated cost: $%s\n' \
  "$result_root" "$elapsed" "$estimated_cost"
