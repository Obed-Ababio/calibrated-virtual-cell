#!/usr/bin/env bash
# ONE COMMAND for the collaborator:  bash slurm/run_all.sh [--no-poscontrol] [--no-state] [--no-cellarity] [--seeds 0,1,2] [--format up_then_down|interleaved]
# Submits: positive control (GPU, ~25 min) + LoRA grid job array (15 GPU shards) + STATE (GPU, optional) -> scoring + push (CPU, after all).
set -euo pipefail
cd "$(dirname "$0")/.."; export REPO_DIR="$PWD"
[ -f slurm/cluster.env ] || { echo "run: bash slurm/setup_env.sh first"; exit 1; }
source slurm/cluster.env
POS=1; STATE=1; CELLARITY=1; SEEDS="0,1,2"; FORMAT="up_then_down"
while [ $# -gt 0 ]; do case "$1" in --no-poscontrol) POS=0;; --no-state) STATE=0;; --no-cellarity) CELLARITY=0;; --seeds) SEEDS="$2"; shift;; --format) FORMAT="$2"; shift;; esac; shift; done
mkdir -p logs
RUNNING=$(squeue -h -u "$USER" -o '%j' 2>/dev/null | grep -c '^cvc-' || true)
if [ "${RUNNING:-0}" -gt 0 ] && [ "${FORCE:-0}" != 1 ]; then
  echo "There are already $RUNNING cvc jobs in the queue. Not submitting duplicates."
  echo "  see them:        squeue -u \$USER"
  echo "  submit anyway:   FORCE=1 bash slurm/run_all.sh"
  exit 0
fi
COMMON=(--partition="$SLURM_PARTITION" "${SLURM_CPUS_FLAG:---cpus-per-task}=$SLURM_CPUS" --mem="$SLURM_MEM" --export=ALL,REPO_DIR="$REPO_DIR",TARGET_FORMAT="$FORMAT",SLURM_GEN_BATCH="${SLURM_GEN_BATCH:-8}" ${SLURM_ACCOUNT:+--account=$SLURM_ACCOUNT} $SLURM_EXTRA)
# shellcheck disable=SC2206  -- SLURM_GPU_REQ is intentionally word-split (may hold several flags)
GPU=(${SLURM_GPU_REQ:---gres=gpu:1} --time="$SLURM_TIME_GPU")
DEPS=""
if [ "$POS" = 1 ]; then J=$(sbatch --parsable "${COMMON[@]}" "${GPU[@]}" slurm/poscontrol.sbatch); echo "positive control: job $J"; DEPS="$DEPS:$J"; fi
# array indices: fold = idx%5, seed = idx/5
IDX=$(python3 -c "s=[int(x) for x in '$SEEDS'.split(',')]; print(','.join(str(5*q+f) for q in s for f in range(5)))")
J=$(sbatch --parsable "${COMMON[@]}" "${GPU[@]}" --array="$IDX" slurm/lora_grid.sbatch); echo "LoRA grid array: job $J (tasks $IDX)"; DEPS="$DEPS:$J"
if [ "$STATE" = 1 ]; then J=$(sbatch --parsable "${COMMON[@]}" "${GPU[@]}" slurm/state.sbatch); echo "STATE: job $J"; DEPS="$DEPS:$J"; fi
if [ "$CELLARITY" = 1 ]; then J=$(sbatch --parsable "${COMMON[@]}" "${GPU[@]}" slurm/cellarity.sbatch); echo "Cellarity (2nd primary dataset): job $J"; DEPS="$DEPS:$J"; fi
CPU_ONLY=(--partition="${SLURM_CPU_PARTITION:-$SLURM_PARTITION}" --cpus-per-task="$SLURM_CPUS" --mem="$SLURM_MEM" --export=ALL,REPO_DIR="$REPO_DIR",TARGET_FORMAT="$FORMAT" ${SLURM_ACCOUNT:+--account=$SLURM_ACCOUNT} $SLURM_EXTRA)
J=$(sbatch --parsable "${CPU_ONLY[@]}" --time="$SLURM_TIME_CPU" --dependency="afterany${DEPS}" slurm/score_and_push.sbatch); echo "score+push (after all): job $J"
echo ">> monitor: squeue -u \$USER ; logs in $REPO_DIR/logs ; results branch: $RESULTS_BRANCH"
