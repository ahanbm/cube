#!/usr/bin/env bash
# ==============================================================================
# 4x4x4 Stage 2 (Edges) DAVI Training Script for NVIDIA L40 GPU
# ==============================================================================
# Trains a cost-to-go network on the 24 center + 48 wing stickers (72 stickers,
# 432-dim one-hot input) using all 36 4x4 moves (outer + wide) and the
# reduction goal (centers_solved & edges_paired).
#
# Expected runtime on NVIDIA L40:
#   - 60,000 iterations:  ~2.2 to 2.7 hours (at ~0.13-0.16s/iter)
#   - 120,000 iterations: ~4.3 to 5.3 hours
#   - Matmul precision is set to 'high' (TF32) for Ada Lovelace Tensor Cores
# ==============================================================================

set -euo pipefail

# Configuration defaults (override via environment variables or CLI)
ITERATIONS="${ITERATIONS:-60000}"
RUN_DIR="${RUN_DIR:-runs/4x4-stage2-l40}"
MAX_SCRAMBLE="${MAX_SCRAMBLE:-25}"
STAGE2_MAX_SCRAMBLE="${STAGE2_MAX_SCRAMBLE:-100}"  # centers-solved half; needs ~100 steps to scramble the edges
BATCH_SIZE="${BATCH_SIZE:-10000}"
TARGET_CHUNK="${TARGET_CHUNK:-0}"
HIDDEN1="${HIDDEN1:-1000}"
HIDDEN2="${HIDDEN2:-500}"
NUM_BLOCKS="${NUM_BLOCKS:-2}"
UPDATE_REL_THRESHOLD="${UPDATE_REL_THRESHOLD:-0.08}"
EVAL_INTERVAL="${EVAL_INTERVAL:-2500}"
CHECKPOINT_INTERVAL="${CHECKPOINT_INTERVAL:-5000}"
MATMUL_PRECISION="${MATMUL_PRECISION:-high}"
DEVICE="${DEVICE:-cuda}"

FOREGROUND=false
RESUME_DIR=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --foreground|-f)
            FOREGROUND=true
            shift
            ;;
        --resume)
            if [[ $# -lt 2 ]]; then
                echo "Error: --resume requires a RUN_DIR argument." >&2
                exit 1
            fi
            RESUME_DIR="$2"
            RUN_DIR="$2"
            shift 2
            ;;
        --help|-h)
            echo "Usage: ./cube_rl/train_4x4_stage2_l40.sh [--foreground] [--resume RUN_DIR] [ITERATIONS]"
            echo ""
            echo "Options:"
            echo "  --foreground, -f     Run in the foreground instead of detached background process"
            echo "  --resume RUN_DIR     Resume training from RUN_DIR/checkpoint.pt"
            echo "  ITERATIONS           Target total iterations (default: 60000, ~2.5 hrs on L40)"
            echo ""
            echo "Environment overrides:"
            echo "  RUN_DIR, MAX_SCRAMBLE, STAGE2_MAX_SCRAMBLE, BATCH_SIZE, TARGET_CHUNK, HIDDEN1, HIDDEN2,"
            echo "  NUM_BLOCKS, UPDATE_REL_THRESHOLD, EVAL_INTERVAL, CHECKPOINT_INTERVAL,"
            echo "  MATMUL_PRECISION, DEVICE"
            exit 0
            ;;
        *)
            if [[ "$1" =~ ^[0-9]+$ ]]; then
                ITERATIONS="$1"
                shift
            else
                echo "Error: unknown argument '$1' (use --help for usage)" >&2
                exit 1
            fi
            ;;
    esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "$REPO_DIR"

# Locate python: prefer active virtualenv, then local .venv, then PATH
if [ -n "${VIRTUAL_ENV:-}" ] && [ -x "${VIRTUAL_ENV}/bin/python" ]; then
    PYTHON="${VIRTUAL_ENV}/bin/python"
elif [ -x "${SCRIPT_DIR}/.venv/bin/python" ]; then
    PYTHON="${SCRIPT_DIR}/.venv/bin/python"
elif [ -x "${REPO_DIR}/.venv/bin/python" ]; then
    PYTHON="${REPO_DIR}/.venv/bin/python"
elif command -v python &>/dev/null; then
    PYTHON="python"
elif command -v python3 &>/dev/null; then
    PYTHON="python3"
else
    echo "Error: Python executable not found. Please run ./cube_rl/setup.sh first." >&2
    exit 1
fi

mkdir -p "$RUN_DIR"
LOG_FILE="${RUN_DIR}/train.log"

if [ -n "$RESUME_DIR" ]; then
    CMD=(
        "$PYTHON" -u -m cube_rl.train
        --resume "$RESUME_DIR"
        --iterations "$ITERATIONS"
        --eval-interval "$EVAL_INTERVAL"
        --checkpoint-interval "$CHECKPOINT_INTERVAL"
        --matmul-precision "$MATMUL_PRECISION"
        --device "$DEVICE"
        --run-dir "$RUN_DIR"
    )
else
    CMD=(
        "$PYTHON" -u -m cube_rl.train
        --n 4
        --stage edges
        --iterations "$ITERATIONS"
        --batch-size "$BATCH_SIZE"
        --max-scramble "$MAX_SCRAMBLE"
        --stage2-max-scramble "$STAGE2_MAX_SCRAMBLE"
        --target-chunk "$TARGET_CHUNK"
        --hidden1 "$HIDDEN1"
        --hidden2 "$HIDDEN2"
        --num-blocks "$NUM_BLOCKS"
        --update-rel-threshold "$UPDATE_REL_THRESHOLD"
        --eval-interval "$EVAL_INTERVAL"
        --checkpoint-interval "$CHECKPOINT_INTERVAL"
        --matmul-precision "$MATMUL_PRECISION"
        --device "$DEVICE"
        --run-dir "$RUN_DIR"
    )
fi

EST_MIN_HRS=$(( ITERATIONS * 130 / 3600000 ))
EST_MAX_HRS=$(( (ITERATIONS * 160 + 3599999) / 3600000 ))

echo "===================================================================="
echo " Starting 4x4x4 Stage 2 (Edges) DAVI Training"
echo "===================================================================="
echo " - Cube / Stage:       4x4x4 / stage=edges (72 stickers -> 432-dim)"
if [ -n "$RESUME_DIR" ]; then
echo " - Resuming From:      $RESUME_DIR/checkpoint.pt"
echo " - Target Iterations:  $ITERATIONS"
else
echo " - Iterations:         $ITERATIONS"
echo " - Est. L40 Runtime:   ~${EST_MIN_HRS} to ${EST_MAX_HRS} hours (at ~0.13-0.16s/iter)"
echo " - Batch Size:         $BATCH_SIZE (target_chunk=$TARGET_CHUNK)"
echo " - Max Scramble Depth: $MAX_SCRAMBLE (centers-solved half: $STAGE2_MAX_SCRAMBLE)"
echo " - Network:            ${HIDDEN1} -> ${HIDDEN2}, ${NUM_BLOCKS} res blocks"
echo " - Rel Target Sync:    $UPDATE_REL_THRESHOLD"
fi
echo " - Device / Precision: $DEVICE / $MATMUL_PRECISION"
echo " - Output Directory:   $RUN_DIR"
echo " - Log File:           $LOG_FILE"
echo "===================================================================="

if [ "$FOREGROUND" = true ]; then
    echo "Running in foreground..."
    exec "${CMD[@]}" 2>&1 | tee -a "$LOG_FILE"
else
    nohup "${CMD[@]}" >> "$LOG_FILE" 2>&1 &
    PID=$!
    echo "Training launched in background with PID: $PID"
    echo ""
    echo "Useful commands:"
    echo "  Follow live log:     tail -f $LOG_FILE"
    echo "  Check GPU status:    nvidia-smi"
    echo "  Check process:       ps -p $PID"
    echo "  Stop training:       kill $PID"
    echo ""
    echo "When finished, evaluate in the staged 4x4 solver:"
    echo "  $PYTHON -m cube_rl.staged --edges-checkpoint $RUN_DIR/checkpoint.pt --depth 10 --count 5"
    echo ""
fi
