#!/usr/bin/env bash
# One-time environment setup on the cluster login node. Usage: bash slurm/setup_env.sh
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f slurm/cluster.env ] || { cp slurm/cluster.env.example slurm/cluster.env; echo ">> created slurm/cluster.env - edit partition/account/gres, then re-run"; exit 1; }
source slurm/cluster.env
if [ -n "${VENV_DIR:-}" ]; then
  python3 -m venv "$VENV_DIR"; source "$VENV_DIR/bin/activate"
else
  command -v mamba >/dev/null && CONDA=mamba || CONDA=conda
  $CONDA env list | grep -q "^$CONDA_ENV " || $CONDA create -y -n "$CONDA_ENV" python=3.11
  eval "$($CONDA shell.bash hook)"; $CONDA activate "$CONDA_ENV"
fi
pip install -q -U pip
pip install -q -r requirements.txt peft datasets pytest
pip install -q arc-state cell-load 2>/dev/null || echo ">> arc-state not installed (STATE jobs will be skipped unless you install it)"
python -c "import torch; print('torch', torch.__version__, 'cuda build:', torch.version.cuda)"
mkdir -p "$SCRATCH_DIR" "$HF_HOME_DIR"
echo ">> Hugging Face login (your own token; you must have accepted the terms at huggingface.co/google/cellgemma-e4b and huggingface.co/datasets/vevotx/Tahoe-100M)"
HF_HOME="$HF_HOME_DIR" huggingface-cli login || true
HF_HOME="$HF_HOME_DIR" python -c "from huggingface_hub import HfApi; a=HfApi(); a.repo_info('google/cellgemma-e4b'); print('CellGemma access OK')"
pytest -q tests
echo ">> setup complete. Next: bash slurm/run_all.sh"
