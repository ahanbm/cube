#!/usr/bin/env bash
# Install CayleyPy's 4x4 solver (github.com/khoruzhii/cayleypy-cube) in its own
# environment, pinned to the commit cube_rl/cayley.py was built against.
#
#   scripts/cayleypy/setup.sh            # NVIDIA GPU (CUDA 12.8 wheels; needed for RTX 50xx)
#   TORCH_INDEX=cpu scripts/cayleypy/setup.sh   # CPU-only Linux
#   TORCH_INDEX=pypi scripts/cayleypy/setup.sh  # macOS (CPU; test.py has no MPS path)
#
# Result: third_party/cayleypy-cube/ with its own .venv. Needs git and uv.
set -euo pipefail

COMMIT=f02604fa7b665b82e5fbe5692b336a4fe4a01bdc
REPO=https://github.com/khoruzhii/cayleypy-cube.git
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
DEST="$ROOT/third_party/cayleypy-cube"
TORCH_INDEX="${TORCH_INDEX:-cu128}"

command -v uv >/dev/null || {
    echo "uv not found. Install it (no admin rights needed), then rerun:" >&2
    echo "  curl -LsSf https://astral.sh/uv/install.sh | sh && source ~/.local/bin/env" >&2
    exit 1
}

if [ ! -d "$DEST/.git" ]; then
    git clone "$REPO" "$DEST"
fi
git -C "$DEST" -c advice.detachedHead=false checkout "$COMMIT"
[ "$(git -C "$DEST" rev-parse HEAD)" = "$COMMIT" ] || { echo "not at $COMMIT" >&2; exit 1; }

uv venv --allow-existing --python 3.12 "$DEST/.venv"
PY="$DEST/.venv/bin/python"
case "$TORCH_INDEX" in
    pypi) uv pip install --python "$PY" "torch==2.9.1" ;;
    *)    uv pip install --python "$PY" "torch==2.9.1" --index-url "https://download.pytorch.org/whl/$TORCH_INDEX" ;;
esac
# Its requirements.txt asks for torch>=2,<3, tqdm>=4,<5, pandas>=1,<3; these are the versions tested.
uv pip install --python "$PY" "tqdm==4.70.1" "pandas==2.3.3" "numpy==2.5.4"

"$PY" -c "import torch; print('torch', torch.__version__, '| CUDA available:', torch.cuda.is_available())"
