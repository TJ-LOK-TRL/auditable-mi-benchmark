#!/bin/bash
# run.sh <neural|classical> [options of scripts/benchmark.py, e.g. --dataset BCICompIV2a --model EEGNet]
# Runs configs/<name>.yaml with the engine in engine_161396c.tar.gz. Everything is written under
# $TRAINING_WORK (default: work/ next to this script). Finished entries are kept in
# work/out/<name>/.cache/ and skipped when the command is run again.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WORK=$(mkdir -p "${TRAINING_WORK:-$HERE/work}" && cd "${TRAINING_WORK:-$HERE/work}" && pwd)
NAME=$1; shift
E=$WORK/engine_161396c
mkdir -p "$WORK/configs" "$WORK/logs"
[ -d "$E" ] || tar -xzf "$HERE/engine_161396c.tar.gz" -C "$WORK"
sed "s|@WORK@|$WORK|g" "$HERE/configs/$NAME.yaml" > "$WORK/configs/$NAME.yaml"
cd "$E"   # the engine reads configs/cuda_graphs_validated.yaml relative to the working directory
export PYTHONPATH="$E"
python -c "import src, sys; sys.exit(0 if src.__file__.startswith('$E/') else 'src is not imported from $E')"
python scripts/benchmark.py --config "$WORK/configs/$NAME.yaml" "$@" 2>&1 | tee -a "$WORK/logs/$NAME.log"
