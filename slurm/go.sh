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
WANT_VER=$(awk -F= '/^CVC_CONF_VERSION=/{print $2; exit}' slurm/cluster.env.example)
if [ -f slurm/cluster.env ]; then
  HAVE_VER=$(awk -F= '/^CVC_CONF_VERSION=/{print $2; exit}' slurm/cluster.env)
  if [ "${HAVE_VER:-0}" != "$WANT_VER" ]; then
    mv slurm/cluster.env "slurm/cluster.env.old.$$"
    say "    settings file was out of date (v${HAVE_VER:-0} -> v$WANT_VER); regenerating. Old copy: slurm/cluster.env.old.$$"
  fi
fi
if [ ! -f slurm/cluster.env ]; then
  # --- known-cluster presets (exact settings beat auto-detection) ---
  CLUSTER=$(scontrol show config 2>/dev/null | awk -F= '/ClusterName/{gsub(/ /,"",$2); print $2}')
  case "$CLUSTER" in
    bouchet)   # Yale YCRC Bouchet: gpu = 2-day batch, 32 GPUs/user, L40S+A40 are 48 GB
      PRESET_PART=gpu; PRESET_GPU='--gpus=1 --constraint=gpu:l40s|gpu:a40'; PRESET_CPUFLAG=--cpus-per-gpu; PRESET_TIME=2-00:00:00; PRESET_MODULES=miniconda; PRESET_CPUPART=day ;;
    mccleary|grace)  # Yale YCRC: gpu = 1-day, a100 80 GB
      PRESET_PART=gpu; PRESET_GPU='--gpus=a100:1'; PRESET_CPUFLAG=--cpus-per-gpu; PRESET_TIME=1-00:00:00; PRESET_MODULES=miniconda; PRESET_CPUPART=day ;;
    hopper)
      PRESET_PART=gpu; PRESET_GPU='--gpus=h200:1'; PRESET_CPUFLAG=--cpus-per-gpu; PRESET_TIME=2-00:00:00; PRESET_MODULES=miniconda; PRESET_CPUPART=day ;;
  esac
  if [ -n "${PRESET_PART:-}" ]; then
    ACCT=$(sacctmgr -nP show assoc user="$USER" format=account 2>/dev/null | head -1)
    sed -e "s%^SLURM_PARTITION=.*%SLURM_PARTITION=${PRESET_PART}%" -e "s%^SLURM_GPU_REQ=.*%SLURM_GPU_REQ=\"${PRESET_GPU}\"%" \
        -e "s%^SLURM_CPUS_FLAG=.*%SLURM_CPUS_FLAG=\"${PRESET_CPUFLAG}\"%" -e "s%^SLURM_TIME_GPU=.*%SLURM_TIME_GPU=${PRESET_TIME}%" \
        -e "s%^MODULES=.*%MODULES=\"${PRESET_MODULES:-}\"%" -e "s%^SLURM_CPU_PARTITION=.*%SLURM_CPU_PARTITION=${PRESET_CPUPART:-}%" \
        -e "s%^SLURM_ACCOUNT=.*%SLURM_ACCOUNT=${ACCT}%" slurm/cluster.env.example > slurm/cluster.env
    say "    recognised cluster '${CLUSTER}': partition=${PRESET_PART}  ${PRESET_GPU}  time=${PRESET_TIME}"
  else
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
  CPUPART=$(sinfo -h -o '%P %G' 2>/dev/null | awk '$2=="(null)"{gsub(/\*/,"",$1); print $1; exit}')
  ACCT=$(sacctmgr -nP show assoc user="$USER" format=account 2>/dev/null | head -1)
  sed -e "s%^SLURM_CPU_PARTITION=.*%SLURM_CPU_PARTITION=${CPUPART:-}%" -e "s%^SLURM_PARTITION=.*%SLURM_PARTITION=${PART}%" -e "s%^SLURM_GPU_REQ=.*%SLURM_GPU_REQ=\"${GPUREQ}\"%" \
      -e "s%^SLURM_ACCOUNT=.*%SLURM_ACCOUNT=${ACCT}%" slurm/cluster.env.example > slurm/cluster.env
  say "    detected: partition=${PART}  gpus=${GPUREQ}  account=${ACCT:-none}"
  fi
  echo "    (if a job is later rejected for a bad partition/account, edit slurm/cluster.env and re-run this script)"
fi
source slurm/cluster.env
source slurm/_modules.sh     # makes `module`/conda usable here, not just inside setup_env.sh
source slurm/_scratch.sh     # resolves SCRATCH_DIR/HF_HOME_DIR if cluster.env leaves them blank

for stale in "$HOME/project/conda_envs/cvc" "$HOME/.conda/envs/cvc"; do
  [ -d "$stale" ] && echo "    NOTE: an older environment is using space at $stale
          once the jobs are running you can reclaim it with:  rm -rf '$stale'"
done
say "2/5  Installing software (first run only, ~10 minutes)"
if [ ! -f "$SCRATCH_DIR/.env_ready" ]; then
  bash slurm/setup_env.sh || die "setup failed - send the messages above to Obed"
  source slurm/cluster.env   # setup_env.sh writes CONDA_ENV / VENV_DIR / SCRATCH_DIR back into it
  source slurm/_scratch.sh
  mkdir -p "$SCRATCH_DIR" && touch "$SCRATCH_DIR/.env_ready"
else
  echo "    already installed, skipping"
fi

say "3/5  Checking model access"
if [ -n "${VENV_DIR:-}" ]; then
  source "$VENV_DIR/bin/activate"
else
  cvc_activate_env "$CONDA_ENV" || die "could not activate the python environment at '$CONDA_ENV'"
fi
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
