#!/usr/bin/env bash
# ==============================================================================
# 3x3x3 Rubik's Cube DAVI Training Script for NVIDIA L40 (Ada Lovelace) GPU
# ==============================================================================
# Expected runtime on NVIDIA L40:
#   - 120,000 iterations: ~2.0 to 2.3 hours (vs ~3.5-4 hours on RTX A6000)
#   - Matmul precision is set to 'high' (TF32) for Ada Lovelace 4th-gen Tensor Cores
# ==============================================================================

set -euo pipefail

# Configuration defaults (can be overridden via environment variables or CLI)
ITERATIONS="${ITERATIONS:-120000}"
RUN_DIR="${RUN_DIR:-runs/3x3-l40-120k}"
MAX_SCRAMBLE="${MAX_SCRAMBLE:-30}"
UPDATE_REL_THRESHOLD="${UPDATE_REL_THRESHOLD:-0.08}"
EVAL_INTERVAL="${EVAL_INTERVAL:-2500}"
CHECKPOINT_INTERVAL="${CHECKPOINT_INTERVAL:-5000}"
MATMUL_PRECISION="${MATMUL_PRECISION:-high}"
DEVICE="${DEVICE:-cuda}"

# Parse optional arguments
FOREGROUND=false
for arg in "$@"; do
    case "$arg" in
        --foreground|-f)
            FOREGROUND=true
            shift
            ;;
        --help|-h)
            echo "Usage: ./train_3x3_l40.sh [--foreground] [ITERATIONS]"
            echo ""
            echo "Options:"
            echo "  --foreground, -f   Run in the foreground instead of detached background process"
            echo "  ITERATIONS         Number of iterations (default: 120000, ~2.1 hrs on L40)"
            exit 0
            ;;
        *)
            if [[ "$arg" =~ ^[0-9]+$ ]]; then
                ITERATIONS="$arg"
            fi
            ;;
    esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Locate python: prefer active virtualenv, then local .venv, then PATH
if [ -n "${VIRTUAL_ENV:-}" ] && [ -x "${VIRTUAL_ENV}/bin/python" ]; then
    PYTHON="${VIRTUAL_ENV}/bin/python"
elif [ -x "${SCRIPT_DIR}/.venv/bin/python" ]; then
    PYTHON="${SCRIPT_DIR}/.venv/bin/python"
elif command -v python &>/dev/null; then
    PYTHON="python"
elif command -v python3 &>/dev/null; then
    PYTHON="python3"
else
    echo "Error: Python executable not found. Please run ./setup.sh first." >&2
    exit 1
fi

mkdir -p "$RUN_DIR"
LOG_FILE="${RUN_DIR}/train.log"

CMD=(
    "$PYTHON" -u -m cube_rl.train
    --n 3
    --iterations "$ITERATIONS"
    --max-scramble "$MAX_SCRAMBLE"
    --update-rel-threshold "$UPDATE_REL_THRESHOLD"
    --eval-interval "$EVAL_INTERVAL"
    --checkpoint-interval "$CHECKPOINT_INTERVAL"
    --matmul-precision "$MATMUL_PRECISION"
    --device "$DEVICE"
    --run-dir "$RUN_DIR"
)

echo "===================================================================="
echo " Starting 3x3x3 DAVI Training on NVIDIA L40"
echo "===================================================================="
echo " - Cube Size:          3x3x3"
echo " - Iterations:         $ITERATIONS"
echo " - Est. L40 Runtime:   ~$(( ITERATIONS * 65 / 3600000 )) to $(( ITERATIONS * 70 / 3600000 )) hours (at ~0.065s/iter)"
echo " - Max Scramble Depth: $MAX_SCRAMBLE"
echo " - Rel Target Sync:    $UPDATE_REL_THRESHOLD"
echo " - Matmul Precision:   $MATMUL_PRECISION (TF32)"
echo " - Output Directory:   $RUN_DIR"
echo " - Log File:           $LOG_FILE"
echo "===================================================================="

if [ "$FOREGROUND" = true ]; then
    echo "Running in foreground..."
    exec "${CMD[@]}" 2>&1 | tee "$LOG_FILE"
else
    nohup "${CMD[@]}" > "$LOG_FILE" 2>&1 &
    PID=$!
    echo " Training launched in background with PID: $PID"
    echo ""
    echo "Useful commands:"
    echo "  Follow live log:     tail -f $LOG_FILE"
    echo "  Check GPU status:    nvidia-smi"
    echo "  Check process:       ps -p $PID"
    echo "  Stop training:       kill $PID"
    echo ""
fi
