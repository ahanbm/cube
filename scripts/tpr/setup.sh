#!/usr/bin/env bash
# Build Chen Shuang's TPR 4x4 solver (github.com/cs0x7f/TPR-4x4x4-Solver), pinned
# to the commit cube_rl/tpr.py was written against, plus our batch wrapper.
#
#   scripts/tpr/setup.sh
#
# Result: third_party/TPR-4x4x4-Solver/ with threephase.jar and TprBatch.class.
# Needs git and a JDK. Lookup tables (~20 MB) are generated on the first solve.
set -euo pipefail

COMMIT=e432528210ddcc4fb75586a14163b172795caa9f
REPO=https://github.com/cs0x7f/TPR-4x4x4-Solver.git
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
DEST="$ROOT/third_party/TPR-4x4x4-Solver"

if [ ! -d "$DEST/.git" ]; then
    git clone "$REPO" "$DEST"
fi
git -C "$DEST" -c advice.detachedHead=false checkout "$COMMIT"
[ "$(git -C "$DEST" rev-parse HEAD)" = "$COMMIT" ] || { echo "not at $COMMIT" >&2; exit 1; }

(cd "$DEST" && sh make.sh)
javac -cp "$DEST/threephase.jar:$DEST/twophase.jar" -d "$DEST" "$ROOT/scripts/tpr/TprBatch.java"
echo "built $DEST"
