#!/usr/bin/env bash
# Rerun the README tables that depend on the original October chips.
#
#   bash wp/0_reproduce/rerun_original.sh <original_data> [stage ...]
#
# <original_data> is the folder copied from the original machine (read-only here), holding
#   chips2/<region>/   everglades, jamaica, mekong, sundarbans: the README's 4-region LORO set
#   chips/<region>/    the 10-region set of the receptive-field sweep (optional)
#   temporal/<region>/ multi-year chips (optional; change numbers)
# Stages, in priority order (default: all whose data is present):
#   loro     table 2.1 LORO, 4 regions                      -> orig/results
#   pooled   table 2.1 pooled column, 10 regions            -> orig/results
#   unseen   table 2.3, Baja north                          -> orig/results
#   rf       figure 2: matched 10 m vs 630 m, Mekong sweep  -> orig/results (sweep trained in orig_sweep/)
#   change   2.4 / 2.5 change numbers                       -> orig/results
# Before anything runs, every index.csv is checked against the sha256 recorded in
# chip_indexes_original/README.md on origin/chip-indexes-original; a mismatch stops the script.
# The seven single-pass regions are taken from <original_data>/chips when present, otherwise
# from the Dec 16 pull in data/chips, whose index files differ in bytes but must name the same
# chips at the same grid corners (--same-footprints-ok; the four LORO regions and the sweep
# set's own jamaica / mekong / sundarbans are always held to the hash).
# Nothing is written under <original_data>: orig/data holds links only.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
SRC="${1:?usage: rerun_original.sh <original_data> [stage ...]}"; shift || true
PY="${PY:-python}"
cd "$HERE"
R4="everglades jamaica mekong sundarbans"
R7="mahakam matang mexico_pacific niger_delta papua para rufiji"
SWEEP_TRAIN="jamaica mahakam matang mexico_pacific niger_delta papua para rufiji sundarbans"

link() {  # link <target dir> <name>
  [ -e "$2" ] && return 0
  if command -v cygpath >/dev/null 2>&1; then
    cmd //c mklink //J "$(cygpath -w "$2")" "$(cygpath -w "$1")" >/dev/null
  else
    ln -s "$1" "$2"
  fi
}
has() { [ -f "$1/index.csv" ]; }

# --- orig/data/chips: chips2 for the four, single-pass regions for the other seven
mkdir -p orig/data/chips orig/logs
for r in $R4; do has "$SRC/chips2/$r" || { echo "missing $SRC/chips2/$r"; exit 1; }; link "$SRC/chips2/$r" "orig/data/chips/$r"; done
for r in $R7; do
  if has "$SRC/chips/$r"; then link "$SRC/chips/$r" "orig/data/chips/$r"; else link "$HERE/data/chips/$r" "orig/data/chips/$r"; fi
done
"$PY" verify_indexes.py orig/data/chips --set chips2 --same-footprints-ok
[ -e data/test ] && link "$HERE/data/test" orig/data/test

# --- orig_sweep/data/chips: the 10-region set of the receptive-field sweep (own jamaica, mekong, sundarbans)
SWEEP=0
if has "$SRC/chips/mekong" && has "$SRC/chips/jamaica" && has "$SRC/chips/sundarbans"; then
  mkdir -p orig_sweep/data/chips
  for r in mekong $SWEEP_TRAIN; do
    if has "$SRC/chips/$r"; then link "$SRC/chips/$r" "orig_sweep/data/chips/$r"; else link "$HERE/data/chips/$r" "orig_sweep/data/chips/$r"; fi
  done
  "$PY" verify_indexes.py orig_sweep/data/chips --set chips --same-footprints-ok && SWEEP=1
fi
TEMPORAL=0
if [ -d "$SRC/temporal" ]; then link "$SRC/temporal" orig/data/temporal_src; TEMPORAL=1; fi

run() { WORKDIR="$HERE/orig" bash "$HERE/reproduce_all.sh" "$@"; }
S=orig/logs/status.txt
for st in ${@:-loro pooled unseen rf change}; do
  case $st in
    loro)   run loro ;;
    pooled) run pooled ;;
    unseen) run unseen ;;
    rf)     run rf_matched
            if [ $SWEEP = 1 ]; then
              SWEEP_TRAIN="$SWEEP_TRAIN" WORKDIR="$HERE/orig_sweep" bash "$HERE/reproduce_all.sh" rf_sweep
              cp -r orig_sweep/results/model_comparison/rf_sweep_* orig/results/model_comparison/
            else echo "rf sweep skipped: no verified sweep chip set" | tee -a $S; fi
            "$PY" rf_table.py orig/results ;;
    change) if [ $TEMPORAL = 1 ]; then
              # change runs write a pixel cache next to the chips, so they read a local folder of
              # links, one per region, never the source folder itself
              mkdir -p orig/data/temporal
              for d in "$SRC"/temporal/*/; do r=$(basename "$d"); case $r in _*) ;; *) mkdir -p "orig/data/temporal/$r"
                for f in "$d"*; do [ -e "orig/data/temporal/$r/$(basename "$f")" ] || ln "$f" "orig/data/temporal/$r/" 2>/dev/null || cp "$f" "orig/data/temporal/$r/"; done ;; esac; done
              run change sweep report
            else echo "change skipped: no temporal chips in $SRC" | tee -a $S; fi ;;
    *) echo "unknown stage $st"; exit 1 ;;
  esac
  echo "done: $st $(date '+%F %T')" >> $S
done
"$PY" collect.py
