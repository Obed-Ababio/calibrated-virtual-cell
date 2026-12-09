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
