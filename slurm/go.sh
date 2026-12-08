#!/usr/bin/env bash
# ONE COMMAND. Sets everything up and submits every job. Safe to re-run: it skips what is already done.
#   bash slurm/go.sh
# It will pause once to ask you to paste a Hugging Face token (instructions printed on screen).
set -uo pipefail
cd "$(dirname "$0")/.."; REPO_DIR="$PWD"; export REPO_DIR
say() { printf '\n\033[1m==> %s\033[0m\n' "$*"; }
die() { printf '\n\033[31mSTOPPED: %s\033[0m\n' "$*" >&2; exit 1; }

say "1/5  Checking the cluster"
command -v sbatch >/dev/null || die "This machine has no SLURM ('sbatch' not found). Run this on the cluster's login node, not your laptop."
if [ ! -f slurm/cluster.env ]; then
  # auto-detect a GPU partition and the gres string from sinfo
  PART=$(sinfo -h -o '%P %G' 2>/dev/null | awk '$2 ~ /gpu/ {gsub(/\*/,"",$1); print $1; exit}')
  GRES=$(sinfo -h -o '%G' 2>/dev/null | grep -o 'gpu:[^ ,()]*' | head -1 | sed 's/:[0-9]*$//')
  [ -n "${PART:-}" ] || PART=$(sinfo -h -o '%P' 2>/dev/null | head -1 | tr -d '*')
  # Prefer GPUs with >= 40 GB. If the cluster advertises them as node FEATURES (gpu:l40s etc.) rather than
  # gres, use the --gpus + --constraint style instead.
  FEATS=$(sinfo -h -o '%f' 2>/dev/null | tr ',' '\n' | grep -oi 'gpu:[a-z0-9_]*' | sort -u)
  BIG=$(echo "$FEATS" | grep -Ei 'l40s|a40|a100|h100|a6000|l40|rtx_6000' | paste -sd'|' -)
  if [ -n "$BIG" ]; then
    GPUREQ="--gpus=1 --constraint=${BIG}"
  elif [ -n "${GRES:-}" ]; then
    GPUREQ="--gres=${GRES}:1"
  else
    GPUREQ="--gres=gpu:1"
  fi
  ACCT=$(sacctmgr -nP show assoc user="$USER" format=account 2>/dev/null | head -1)
  sed -e "s|^SLURM_PARTITION=.*|SLURM_PARTITION=${PART}|" -e "s|^SLURM_GPU_REQ=.*|SLURM_GPU_REQ=\"${GPUREQ}\"|" \
      -e "s|^SLURM_ACCOUNT=.*|SLURM_ACCOUNT=${ACCT}|" slurm/cluster.env.example > slurm/cluster.env
  say "    detected: partition=${PART}  gpus=${GPUREQ}  account=${ACCT:-none}"
  echo "    (if a job is later rejected for a bad partition/account, edit slurm/cluster.env and re-run this script)"
fi
source slurm/cluster.env

say "2/5  Installing software (first run only, ~10 minutes)"
if [ ! -f "$SCRATCH_DIR/.env_ready" ]; then
  bash slurm/setup_env.sh || die "setup failed - send the messages above to Obed"
  mkdir -p "$SCRATCH_DIR"; touch "$SCRATCH_DIR/.env_ready"
else
  echo "    already installed, skipping"
fi

say "3/5  Checking model access"
if [ -n "${VENV_DIR:-}" ]; then source "$VENV_DIR/bin/activate"; else eval "$(conda shell.bash hook)"; conda activate "$CONDA_ENV"; fi
HF_HOME="$HF_HOME_DIR" python -c "
from huggingface_hub import HfApi
a = HfApi()
a.repo_info('google/cellgemma-e4b')
a.repo_info('vevotx/Tahoe-100M', repo_type='dataset')
print('    model + data access OK')
" || die "No access to the model. Open these two pages in a browser, sign in, click 'Agree and access': https://huggingface.co/google/cellgemma-e4b and https://huggingface.co/datasets/vevotx/Tahoe-100M  -- then run this script again."

say "4/5  Rehearsing the whole pipeline (no GPU, ~1 minute)"
CVC_DRY=1 bash slurm/selftest.sh --seeds 0 >/dev/null 2>&1 && echo "    rehearsal passed" || echo "    rehearsal reported problems (continuing; the real jobs log their own errors)"

say "5/5  Submitting all jobs"
bash slurm/run_all.sh "$@" || die "submission failed - send the messages above to Obed"

cat <<'MSG'

----------------------------------------------------------------------
DONE. The jobs are queued and will run on their own, including overnight.

  Check progress:   squeue -u $USER
  When the queue is empty, everything is finished.

Nothing else to do. The final job pushes all results automatically and
prints the branch name in its log (logs/score_*.out).
If anything failed, send Obed the files in the logs/ folder.
----------------------------------------------------------------------
MSG
