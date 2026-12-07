#!/usr/bin/env bash
# Launch a RunPod on-demand GPU pod that clones the repo, runs ONE job under scripts/runpod_job.sh, and stops itself.
# Run this from your laptop. Needs: RUNPOD_API_KEY exported; optional GH_TOKEN (results pushed to a branch).
#
#   bash scripts/runpod_launch.sh <job_name> <max_minutes> <gpu_type_id> -- <command ...>
#   bash scripts/runpod_launch.sh poscontrol 90 "NVIDIA RTX A6000" -- python scripts/17_positive_control_tahoe_gpu.py
#
# Cost control: max_minutes is a hard cap enforced inside the pod; the pod stops itself on exit.
# Check status with:  bash scripts/runpod_launch.sh --status <pod_id>   and stop manually with --stop <pod_id>.
set -euo pipefail
API="https://api.runpod.io/graphql?api_key=${RUNPOD_API_KEY:?export RUNPOD_API_KEY first}"
gql() { curl -s -X POST "$API" -H 'Content-Type: application/json' -d "{\"query\": $(printf '%s' "$1" | python3 -c 'import json,sys; print(json.dumps(sys.stdin.read()))')}"; }

case "${1:-}" in
  --status) gql "query { pod(input: {podId: \"$2\"}) { id name desiredStatus costPerHr runtime { uptimeInSeconds gpus { gpuUtilPercent memoryUtilPercent } } } }"; echo; exit 0 ;;
  --stop)   gql "mutation { podStop(input: {podId: \"$2\"}) { id desiredStatus } }"; echo; exit 0 ;;
  --terminate) gql "mutation { podTerminate(input: {podId: \"$2\"}) }"; echo; exit 0 ;;
  --list)   gql "query { myself { pods { id name desiredStatus costPerHr runtime { uptimeInSeconds } } } }"; echo; exit 0 ;;
esac

JOB="${1:?job name}"; MAX_MIN="${2:?max minutes}"; GPU="${3:?gpu type id, e.g. 'NVIDIA RTX A6000'}"; shift 3
[[ "${1:-}" == "--" ]] && shift
CMD="$*"
IMAGE="${RUNPOD_IMAGE:-runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04}"
REPO_URL="${REPO_URL:-https://github.com/Obed-Ababio/calibrated-virtual-cell.git}"
BRANCH="${REPO_BRANCH:-main}"
DISK_GB="${CONTAINER_DISK_GB:-80}"

# Start command: clone, install, run the job under the credit-safe wrapper. Pod env carries the API key so it can stop itself.
START_CMD="bash -lc 'set -e; mkdir -p /workspace && cd /workspace && (test -d calibrated-virtual-cell || git clone --depth 1 -b ${BRANCH} ${REPO_URL}) && cd calibrated-virtual-cell && pip install -q -r requirements.txt peft datasets && bash scripts/runpod_job.sh ${JOB} ${MAX_MIN} -- ${CMD}; sleep 60'"
START_CMD_JSON=$(printf '%s' "$START_CMD" | python3 -c 'import json,sys; print(json.dumps(sys.stdin.read()))')

read -r -d '' MUT <<EOQ || true
mutation {
  podFindAndDeployOnDemand(input: {
    cloudType: SECURE, gpuCount: 1, gpuTypeId: "${GPU}", name: "cvc-${JOB}",
    imageName: "${IMAGE}", containerDiskInGb: ${DISK_GB}, volumeInGb: 0,
    minVcpuCount: 8, minMemoryInGb: 32, supportPublicIp: true, startSsh: true, ports: "22/tcp",
    dockerArgs: ${START_CMD_JSON},
    env: [
      {key: "RUNPOD_API_KEY", value: "${RUNPOD_API_KEY}"},
      {key: "GH_TOKEN", value: "${GH_TOKEN:-}"},
      {key: "HF_TOKEN", value: "${HF_TOKEN:-}"},
      {key: "TERMINATE_ON_EXIT", value: "${TERMINATE_ON_EXIT:-0}"}
    ]
  }) { id imageName desiredStatus costPerHr machine { gpuDisplayName } }
}
EOQ
echo "[launch] job=$JOB cap=${MAX_MIN}min gpu='$GPU' image=$IMAGE"
echo "[launch] cmd: $CMD"
RESP=$(gql "$MUT"); echo "$RESP"
POD_ID=$(printf '%s' "$RESP" | python3 -c 'import json,sys; d=json.load(sys.stdin); print((d.get("data") or {}).get("podFindAndDeployOnDemand",{}).get("id",""))')
[[ -n "$POD_ID" ]] && echo "[launch] pod $POD_ID started. Status: bash scripts/runpod_launch.sh --status $POD_ID" || { echo "[launch] FAILED"; exit 1; }
