# Sourced by setup_env.sh and _activate.sh. Makes `module` usable in non-interactive shells and
# loads whatever MODULES lists. Silent when the cluster has no module system.
if ! type module >/dev/null 2>&1; then
  for f in /etc/profile.d/modules.sh /etc/profile.d/lmod.sh /usr/share/lmod/lmod/init/bash /etc/profile.d/z00_lmod.sh; do
    [ -r "$f" ] && . "$f" && break
  done
fi
if [ -n "${MODULES:-}" ] && type module >/dev/null 2>&1; then
  for m in $MODULES; do module load "$m" >/dev/null 2>&1 || echo "    (note: 'module load $m' failed; continuing)"; done
fi

# Activate a conda/mamba/micromamba environment from a non-interactive shell.
# mamba 2.x uses `mamba shell hook --shell bash`; conda uses `conda shell.bash hook`. Try all of them.
cvc_activate_env() {
  local env="$1" hooked=0
  if command -v conda >/dev/null 2>&1; then
    local h; h=$(conda shell.bash hook 2>/dev/null) && [ -n "$h" ] && { eval "$h"; hooked=1; }
  fi
  if [ "$hooked" = 0 ] && command -v mamba >/dev/null 2>&1; then
    local h; h=$(mamba shell hook --shell bash 2>/dev/null) && [ -n "$h" ] && { eval "$h"; hooked=1; }
  fi
  if [ "$hooked" = 0 ] && command -v micromamba >/dev/null 2>&1; then
    local h; h=$(micromamba shell hook --shell bash 2>/dev/null) && [ -n "$h" ] && { eval "$h"; hooked=1; }
  fi
  conda activate "$env" 2>/dev/null && return 0
  mamba activate "$env" 2>/dev/null && return 0
  micromamba activate "$env" 2>/dev/null && return 0
  # last resort: put the env's bin directory first on PATH
  local base; base=$( { conda info --base 2>/dev/null || mamba info --base 2>/dev/null; } | head -1 )
  if [ -n "$base" ] && [ -x "$base/envs/$env/bin/python" ]; then
    export PATH="$base/envs/$env/bin:$PATH"; export CONDA_PREFIX="$base/envs/$env"; return 0
  fi
  return 1
}
