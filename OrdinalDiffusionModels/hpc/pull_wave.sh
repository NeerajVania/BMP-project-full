#!/bin/bash
# Pull finished benchmark sets (folders in the cluster's out/bench) to the laptop and check every file by md5.
#   bash hpc/pull_wave.sh            # every set that is not on the laptop yet
#   bash hpc/pull_wave.sh acq ctrl   # only these
# Three sets at a time, each as one tar stream (5000 PNGs copy much faster that way). Safe to run again: a set whose
# files already match is skipped, one that changed on the cluster is pulled again. Nothing is ever deleted.
set -uo pipefail
cd "$(dirname "$0")/.."
HOST="${HOST:-s202301060@10.100.71.161}"
RDIR="${RDIR:-BMP-project/OrdinalDiffusionModels/out/bench}"
LDIR="${LDIR:-out/bench}"
remote() { if [ "$HOST" = local ]; then bash -c "$1"; else ssh -o BatchMode=yes -o ConnectTimeout=15 "$HOST" "$1" 2>/dev/null; fi; }
manifest='find . -type f -print0 | LC_ALL=C sort -z | xargs -0 -r md5sum | sed "s/ [*]/  /"'   # Windows prints " *name"

pull_one() {
  local s="$1" want have
  want=$(remote "cd '$RDIR/$s' && $manifest") || { echo "FAILED   $s: cannot read it on the cluster"; return 1; }
  [ -n "$want" ] || { echo "empty    $s"; return 0; }
  have=$( [ -d "$LDIR/$s" ] && cd "$LDIR/$s" && eval "$manifest" )
  # every cluster file must be here with the same md5; extra laptop files (scores, notes) are fine
  same() { [ -z "$(LC_ALL=C comm -23 <(LC_ALL=C sort <<< "$want") <(LC_ALL=C sort <<< "$have"))" ]; }
  if same; then echo "have it  $s ($(wc -l <<< "$want") files)"; return 0; fi
  mkdir -p "$LDIR/$s"
  remote "cd '$RDIR/$s' && tar cf - ." | tar xf - -C "$LDIR/$s" || { echo "FAILED   $s: transfer broke, run again"; return 1; }
  have=$(cd "$LDIR/$s" && eval "$manifest")
  if same; then echo "PULLED   $s ($(wc -l <<< "$want") files, $(du -sh "$LDIR/$s" | cut -f1), md5 ok)"
  else echo "MISMATCH $s: md5 differs, run again"; return 1; fi
}

if [ $# -gt 0 ]; then sets=("$@"); else
  list=$(remote "cd '$RDIR' && ls -d */") || { echo "cluster not reachable (campus Wi-Fi or VPN?)" >&2; exit 2; }
  mapfile -t sets < <(sed 's#/$##' <<< "$list")
fi
fail=0; running=0
for s in "${sets[@]}"; do
  pull_one "$s" & running=$((running + 1))
  if [ $running -ge 3 ]; then wait -n || fail=1; running=$((running - 1)); fi
done
while [ $running -gt 0 ]; do wait -n || fail=1; running=$((running - 1)); done
[ $fail = 0 ] && echo "all ${#sets[@]} sets verified" || echo "some sets are not complete, run it again" >&2
exit $fail
