# sourced by sbatch scripts
cd "$REPO_DIR"; source slurm/cluster.env
if [ -n "${VENV_DIR:-}" ]; then source "$VENV_DIR/bin/activate"; else eval "$(conda shell.bash hook)"; conda activate "$CONDA_ENV"; fi
export HF_HOME="$HF_HOME_DIR" HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
mkdir -p "$SCRATCH_DIR" logs
