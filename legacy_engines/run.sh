#!/bin/bash
# run.sh <commit> <config> [<stop_fit> <stop_epoch>]
# Runs configs/<config>.yaml with the engine in engines/engine_<commit>.tar.gz. With <stop_fit> and
# <stop_epoch> it runs phase 1 of a resumed entry through run_stop.py instead. Everything is written
# under $LEGACY_WORK (default: work/ next to this script).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WORK=$(mkdir -p "${LEGACY_WORK:-$HERE/work}" && cd "${LEGACY_WORK:-$HERE/work}" && pwd)
C=$1; T=$2; E=$WORK/engines/engine_$C
mkdir -p "$WORK/engines" "$WORK/configs" "$WORK/logs"
[ -d "$E" ] || tar -xzf "$HERE/engines/engine_$C.tar.gz" -C "$WORK/engines"
sed "s|@WORK@|$WORK|g" "$HERE/configs/$T.yaml" > "$WORK/configs/$T.yaml"

# A run that finds checkpoints resumes from them. Only phase 2 of a resumed entry may start with
# checkpoints, the ones phase 1 left.
for d in $(sed -n 's/^ *checkpoint_dir: //p' "$WORK/configs/$T.yaml" | sort -u); do
  case $T in
    *_p2_*) [ -d "$d" ] || { echo "phase 2 needs the checkpoints of phase 1 in $d"; exit 1; } ;;
    *)      [ ! -e "$d" ] || { echo "$d exists: use a new LEGACY_WORK folder"; exit 1; } ;;
  esac
done

cd "$E"   # the engine reads configs/cuda_graphs_validated.yaml relative to the working directory
export PYTHONPATH="$E"
python -c "import src, sys; sys.exit(0 if src.__file__.startswith('$E/') else 'src is not imported from $E')"
if [ $# -eq 4 ]; then
  python "$HERE/run_stop.py" "$E" "$WORK/configs/$T.yaml" "$3" "$4" 2>&1 | tee "$WORK/logs/$T.log"
else
  python scripts/benchmark.py --config "$WORK/configs/$T.yaml" 2>&1 | tee "$WORK/logs/$T.log"
fi
