# sourced by sbatch scripts
cd "$REPO_DIR"; source slurm/cluster.env
source slurm/_modules.sh
source slurm/_scratch.sh
if [ -n "${VENV_DIR:-}" ]; then
  source "$VENV_DIR/bin/activate"
elif command -v conda >/dev/null 2>&1 || command -v mamba >/dev/null 2>&1; then
  cvc_activate_env "$CONDA_ENV" || { echo "ERROR: could not activate conda env '$CONDA_ENV'" >&2; exit 1; }
else
  echo "ERROR: neither VENV_DIR nor conda is available on this node (MODULES='${MODULES:-}')" >&2; exit 1
fi
export HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
mkdir -p "$SCRATCH_DIR" logs
# CVC_DRY=1 runs every python entry point with --dry_run on CPU (self-test; see slurm/selftest.sh)
DRY_FLAG=""; [ "${CVC_DRY:-0}" = 1 ] && DRY_FLAG="--dry_run"
