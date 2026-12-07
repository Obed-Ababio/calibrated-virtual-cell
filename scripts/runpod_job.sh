#!/usr/bin/env bash
# Credit-safe RunPod job wrapper. Runs ONE job command inside a pod, then stops the pod no matter what.
#
# Usage (inside the pod, typically as the pod's start command or via SSH):
#   bash scripts/runpod_job.sh <job_name> <max_minutes> -- <command ...>
# Example:
#   bash scripts/runpod_job.sh lora_k64 240 -- python scripts/16_lora_finetune_cellgemma_gpu.py --k 64
#
# Guarantees:
#   * hard wall-clock cap via `timeout` (job is killed at max_minutes, pod still stops)
#   * results/ and logs are tarred and pushed to the GitHub branch `gpu-results/<job_name>` if GH_TOKEN is set
#     (falls back to leaving the tarball in /workspace/outbox for `runpodctl receive`)
#   * pod is STOPPED (not terminated) via the RunPod API on exit (unless STOP_POD_ON_EXIT=0 for chained jobs), so the disk survives
#     for inspection but GPU billing ends. Set TERMINATE_ON_EXIT=1 to terminate instead (no storage billing).
#
# Required env in the pod: RUNPOD_POD_ID (set automatically by RunPod), RUNPOD_API_KEY (pass as pod env), optional GH_TOKEN.
set -uo pipefail

JOB="${1:?job name}"; MAX_MIN="${2:?max minutes}"; shift 2
[[ "${1:-}" == "--" ]] && shift
REPO_DIR="${REPO_DIR:-/workspace/calibrated-virtual-cell}"
OUTBOX="/workspace/outbox"; mkdir -p "$OUTBOX"
LOG="$OUTBOX/${JOB}_$(date +%Y%m%d_%H%M%S).log"
START=$(date +%s)

stop_pod() {
  local rc=$1
  echo "[runpod_job] job '$JOB' finished rc=$rc after $(( ($(date +%s) - START) / 60 )) min; packaging outputs" | tee -a "$LOG"
  tar -czf "$OUTBOX/${JOB}_results.tgz" -C "$REPO_DIR" results 2>>"$LOG" || true
  if [[ -n "${GH_TOKEN:-}" ]]; then
    ( cd "$REPO_DIR" && git config user.email "runpod@job" && git config user.name "runpod-job" \
      && git checkout -B "gpu-results/${JOB}" && git add -f results && git commit -qm "GPU job ${JOB} results (rc=${rc})" \
      && git push -f "https://${GH_TOKEN}@github.com/Obed-Ababio/calibrated-virtual-cell.git" "gpu-results/${JOB}" ) >>"$LOG" 2>&1 \
      && echo "[runpod_job] pushed branch gpu-results/${JOB}" | tee -a "$LOG" \
      || echo "[runpod_job] WARNING: git push failed; tarball left in $OUTBOX" | tee -a "$LOG"
  fi
  if [[ "$rc" != "0" && "${FAIL_HOLD_MIN:-30}" != "0" ]]; then
    # Job failed: keep the pod alive (GPU idle) for FAIL_HOLD_MIN minutes so the log can be read before the
    # container disk is wiped by the stop. Print the tail to container stdout as a second copy.
    echo "[runpod_job] job FAILED (rc=$rc); holding pod for ${FAIL_HOLD_MIN:-30} min for log inspection" | tee -a "$LOG"
    tail -n 80 "$LOG" >&2
    sleep "$(( ${FAIL_HOLD_MIN:-30} * 60 ))"
  fi
  if [[ "${STOP_POD_ON_EXIT:-1}" != "1" ]]; then
    echo "[runpod_job] STOP_POD_ON_EXIT=0: leaving pod running for the next chained job" | tee -a "$LOG"
  elif [[ -n "${RUNPOD_API_KEY:-}" && -n "${RUNPOD_POD_ID:-}" ]]; then
    local mutation="podStop"; [[ "${TERMINATE_ON_EXIT:-0}" == "1" ]] && mutation="podTerminate"
    echo "[runpod_job] calling $mutation on $RUNPOD_POD_ID" | tee -a "$LOG"
    curl -s -X POST "https://api.runpod.io/graphql?api_key=${RUNPOD_API_KEY}" -H 'Content-Type: application/json' \
      -d "{\"query\":\"mutation { ${mutation}(input: {podId: \\\"${RUNPOD_POD_ID}\\\"}) { id desiredStatus } }\"}" >>"$LOG" 2>&1 || true
  else
    echo "[runpod_job] WARNING: RUNPOD_API_KEY/RUNPOD_POD_ID missing; pod NOT stopped automatically" | tee -a "$LOG"
  fi
}
trap 'stop_pod $?' EXIT

cd "$REPO_DIR" || exit 97
echo "[runpod_job] start job='$JOB' cap=${MAX_MIN}min cmd: $*" | tee -a "$LOG"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee -a "$LOG" || true
timeout --signal=TERM --kill-after=120 "$(( MAX_MIN * 60 ))" "$@" 2>&1 | tee -a "$LOG"
exit "${PIPESTATUS[0]}"
