# Sourced after cluster.env. Picks a large-quota scratch area and points every cache at it, so that
# home/project quotas (Yale: ~/project is small and shared) can never break the install or a job.
if [ -z "${SCRATCH_DIR:-}" ]; then
  for c in "$HOME/palmer_scratch" "${SCRATCH:-}" "${SCRATCH64:-}" "$HOME/scratch60" "$HOME/scratch"; do
    [ -n "$c" ] && [ -d "$c" ] && { SCRATCH_DIR="$c/cvc"; break; }
  done
  SCRATCH_DIR="${SCRATCH_DIR:-$HOME/scratch/cvc}"
  if [ -w slurm/cluster.env ] 2>/dev/null; then
    sed -i.bak "s%^SCRATCH_DIR=.*%SCRATCH_DIR=$SCRATCH_DIR%" slurm/cluster.env && rm -f slurm/cluster.env.bak
  fi
fi
[ -n "${HF_HOME_DIR:-}" ] || HF_HOME_DIR="$SCRATCH_DIR/hf_cache"
mkdir -p "$SCRATCH_DIR" "$HF_HOME_DIR" 2>/dev/null
export SCRATCH_DIR HF_HOME_DIR
export HF_HOME="$HF_HOME_DIR"
export PIP_CACHE_DIR="$SCRATCH_DIR/pip_cache"
export CONDA_PKGS_DIRS="$SCRATCH_DIR/conda_pkgs"
export XDG_CACHE_HOME="$SCRATCH_DIR/cache"
export TMPDIR="${TMPDIR:-$SCRATCH_DIR/tmp}"
mkdir -p "$PIP_CACHE_DIR" "$CONDA_PKGS_DIRS" "$XDG_CACHE_HOME" "$TMPDIR" 2>/dev/null
