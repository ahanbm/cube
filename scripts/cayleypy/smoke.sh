#!/usr/bin/env bash
# Smoke-test the CayleyPy install with its pretrained 4x4 model (444), then
# replay each solution it found in our engine.
#
#   scripts/cayleypy/smoke.sh gpu [device_id]   # README command: 3 Santa scrambles, beam 2^18
#   scripts/cayleypy/smoke.sh cpu               # 1 Santa scramble, beam 2^12, CPU only
#
# The CPU run only proves the setup runs; at beam 2^12 it may not solve.
set -euo pipefail

MODE="${1:-gpu}"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
DEST="$ROOT/third_party/cayleypy-cube"
PY="$DEST/.venv/bin/python"

case "$MODE" in
    gpu) TESTS=3; B=262144; DEVICE="${2:-0}"; HIDE="" ;;
    cpu) TESTS=1; B=4096;   DEVICE=0;         HIDE=1 ;;
    *) echo "usage: $0 gpu [device_id] | cpu" >&2; exit 2 ;;
esac

[ -x "$PY" ] || { echo "$PY not found; run scripts/cayleypy/setup.sh first" >&2; exit 1; }
if [ "$MODE" = gpu ]; then
    # test.py silently falls back to the CPU without CUDA, which at beam 2^18 takes hours
    "$PY" -c "import sys, torch; d = int(sys.argv[1]); \
assert torch.cuda.is_available(), 'CUDA not available: no GPU visible, or the driver is too old for this torch build'; \
print('GPU', d, torch.cuda.get_device_name(d), '| torch', torch.__version__)" "$DEVICE"
fi

# test.py uses CUDA whenever it sees it; hiding the GPUs is the only way to force the CPU.
(cd "$DEST" && ${HIDE:+env CUDA_VISIBLE_DEVICES=} "$PY" test.py --group_id 2 --target_id 0 \
    --tests_num "$TESTS" --dataset santa --num_steps 150 --verbose 0 \
    --epoch 8192 --model_id 444 --B "$B" --device_id "$DEVICE")

PYTHONPATH="$ROOT" "$PY" "$ROOT/scripts/cayleypy/replay.py" \
    "$DEST/logs/test_p002-t000-santa_444_8192_B$B.json"
