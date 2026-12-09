#!/usr/bin/env bash
# One-time environment setup on the cluster login node. Usage: bash slurm/setup_env.sh
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f slurm/cluster.env ] || { cp slurm/cluster.env.example slurm/cluster.env; echo ">> created slurm/cluster.env - edit partition/account/gres, then re-run"; exit 1; }
source slurm/cluster.env
source slurm/_modules.sh
source slurm/_scratch.sh        # resolves SCRATCH_DIR / HF_HOME_DIR and redirects pip+conda caches off home

# Pick an environment manager. Order: explicit VENV_DIR -> conda/mamba (loading a module if needed) -> venv.
if [ -z "${VENV_DIR:-}" ] && ! command -v conda >/dev/null 2>&1 && ! command -v mamba >/dev/null 2>&1; then
  if type module >/dev/null 2>&1; then
    for m in miniconda anaconda Anaconda3 Miniconda3 miniforge mambaforge; do
      module load "$m" >/dev/null 2>&1 && command -v conda >/dev/null 2>&1 && {
        MODULES="${MODULES:+$MODULES }$m"
        sed -i.bak "s%^MODULES=.*%MODULES=\"$MODULES\"%" slurm/cluster.env && rm -f slurm/cluster.env.bak
        echo "    using conda from module '$m' (saved to slurm/cluster.env)"; break; }
    done
  fi
fi
if [ -z "${VENV_DIR:-}" ] && ! command -v conda >/dev/null 2>&1 && ! command -v mamba >/dev/null 2>&1; then
  VENV_DIR="$SCRATCH_DIR/venv"
  sed -i.bak "s%^VENV_DIR=.*%VENV_DIR=$VENV_DIR%" slurm/cluster.env && rm -f slurm/cluster.env.bak
  echo "    no conda on this cluster - using a plain python venv at $VENV_DIR (saved to slurm/cluster.env)"
fi

if [ -n "${VENV_DIR:-}" ]; then
  mkdir -p "$(dirname "$VENV_DIR")"
  [ -d "$VENV_DIR" ] || python3 -m venv "$VENV_DIR" || { echo "python3 -m venv failed; try 'module load Python' first"; exit 1; }
  source "$VENV_DIR/bin/activate"
else
  command -v mamba >/dev/null && CONDA=mamba || CONDA=conda
  # Build the environment BY PREFIX on scratch. A named env goes to home/project, whose quota PyTorch exceeds.
  ENV_PREFIX="$SCRATCH_DIR/conda_env"
  [ -x "$ENV_PREFIX/bin/python" ] || $CONDA create -y -p "$ENV_PREFIX" python=3.11
  CONDA_ENV="$ENV_PREFIX"
  sed -i.bak "s%^CONDA_ENV=.*%CONDA_ENV=$ENV_PREFIX%" slurm/cluster.env && rm -f slurm/cluster.env.bak
  if ! cvc_activate_env "$CONDA_ENV"; then
    echo "    could not activate the '$CONDA_ENV' environment - switching to a plain python venv instead"
    VENV_DIR="$SCRATCH_DIR/venv"
    sed -i.bak "s%^VENV_DIR=.*%VENV_DIR=$VENV_DIR%" slurm/cluster.env && rm -f slurm/cluster.env.bak
    mkdir -p "$(dirname "$VENV_DIR")"; [ -d "$VENV_DIR" ] || python3 -m venv "$VENV_DIR"
    source "$VENV_DIR/bin/activate"
  fi
fi
python -V || { echo "no working python after setup"; exit 1; }
echo "    downloading ~3 GB of packages - this is the slow part, progress is shown below"
pip install -U pip 2>&1 | grep -E "Successfully|ERROR" || true
# --progress-bar on + unbuffered so the screen keeps moving; otherwise this looks frozen for ~10 min
pip install --progress-bar on -r requirements.txt peft datasets pytest 2>&1 \
  | stdbuf -oL grep -E "Collecting|Downloading|Installing collected|Successfully installed|ERROR" \
  | stdbuf -oL cut -c1-100
PIP_RC=${PIPESTATUS[0]}
[ "$PIP_RC" = 0 ] || { echo "package install failed (exit $PIP_RC)"; exit 1; }
pip install -q arc-state cell-load 2>/dev/null && echo "    arc-state installed (STATE jobs enabled)" \
  || echo "    arc-state not available - the STATE jobs will skip themselves, everything else runs"
python -c "import torch; print('torch', torch.__version__, 'cuda build:', torch.version.cuda)"
mkdir -p "$SCRATCH_DIR" "$HF_HOME_DIR"
echo ">> Hugging Face login (your own token; you must have accepted the terms at huggingface.co/google/cellgemma-e4b and huggingface.co/datasets/vevotx/Tahoe-100M)"
HF_HOME="$HF_HOME_DIR" huggingface-cli login || true
HF_HOME="$HF_HOME_DIR" python -c "from huggingface_hub import HfApi; a=HfApi(); a.repo_info('google/cellgemma-e4b'); print('CellGemma access OK')"
pytest -q tests
echo ">> setup complete."
echo "   python env : ${VENV_DIR:-$CONDA_ENV}"
echo "   big files  : $SCRATCH_DIR"
echo "   model cache: $HF_HOME_DIR"
echo ">> Next: bash slurm/run_all.sh"
