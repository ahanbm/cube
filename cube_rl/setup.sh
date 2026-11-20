#!/usr/bin/env bash
# ==============================================================================
# Environment Setup Script for 3x3x3 Rubik's Cube RL on NVIDIA L40 GPU
# ==============================================================================
# Sets up a Python virtual environment, installs PyTorch with CUDA support,
# installs project dependencies, and verifies GPU acceleration.
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "$REPO_DIR"

echo "===================================================================="
echo " Setting up Environment for Cube RL (NVIDIA L40 / CUDA)"
echo "===================================================================="

# 1. Check Python installation
if ! command -v python3 &>/dev/null; then
    echo "Error: python3 is not installed." >&2
    exit 1
fi
PYTHON_VERSION="$(python3 -V 2>&1)"
echo "Detected: $PYTHON_VERSION"

# 2. Check NVIDIA GPU and Driver
if command -v nvidia-smi &>/dev/null; then
    GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)"
    DRIVER_VER="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -n 1)"
    echo "Detected GPU: $GPU_NAME (Driver: $DRIVER_VER)"
else
    echo "Warning: nvidia-smi not found. CUDA acceleration may not be available."
fi

# 3. Create Virtual Environment (.venv)
VENV_DIR="${SCRIPT_DIR}/.venv"
if [ ! -d "$VENV_DIR" ]; then
    echo "Creating virtual environment at $VENV_DIR..."
    if command -v virtualenv &>/dev/null; then
        virtualenv "$VENV_DIR"
    elif python3 -m venv --help &>/dev/null; then
        python3 -m venv "$VENV_DIR"
    else
        echo "Error: Neither 'virtualenv' nor 'python3 -m venv' is available." >&2
        echo "Please install virtualenv: apt-get install -y python3-virtualenv or python3-venv" >&2
        exit 1
    fi
else
    echo "Virtual environment already exists at $VENV_DIR."
fi

VENV_PYTHON="${VENV_DIR}/bin/python"
VENV_PIP="${VENV_DIR}/bin/pip"

# 4. Upgrade pip, setuptools, and wheel
echo "Upgrading pip and packaging tools..."
"$VENV_PIP" install --quiet --upgrade pip setuptools wheel

# 5. Install PyTorch with CUDA support
echo "Checking / Installing PyTorch with CUDA support..."
if ! "$VENV_PYTHON" -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
    echo "Installing PyTorch (CUDA 12.1)..."
    "$VENV_PIP" install torch --index-url https://download.pytorch.org/whl/cu121
else
    echo "PyTorch with CUDA already installed."
fi

# 6. Install Project Dependencies & Editable Package
echo "Installing project dependencies (numpy, pytest, cube-rl)..."
"$VENV_PIP" install "numpy>=1.26" "pytest>=8.0"
"$VENV_PIP" install -e .

# 7. Verification and Sanity Checks
echo "===================================================================="
echo " Running Verification Checks..."
echo "===================================================================="
"$VENV_PYTHON" - << 'EOF'
import torch
import numpy as np
import cube_rl

print(f" - Python:     {torch.sys.version.split()[0]}")
print(f" - PyTorch:    {torch.__version__}")
print(f" - NumPy:      {np.__version__}")
print(f" - CUDA avail: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f" - GPU Device: {torch.cuda.get_device_name(0)}")
    print(f" - Device Cnt: {torch.cuda.device_count()}")
    # Test tensor allocation and matmul precision setting
    x = torch.randn(100, 100, device="cuda")
    y = x @ x
    torch.set_float32_matmul_precision("high")
    print(f" - TF32 Check: OK (CUDA matmul successful on {y.device})")
else:
    print("WARNING: CUDA is not available! Training will run on CPU or fail.")
EOF

# Run test suite to verify engine correctness
echo "Running engine tests with pytest..."
"$VENV_PYTHON" -m pytest cube_rl/tests/test_engine.py cube_rl/tests/test_coords.py -q

echo "===================================================================="
echo " Setup Complete!"
echo "===================================================================="
echo "To activate the environment in your current shell:"
echo "  source cube_rl/.venv/bin/activate"
echo ""
echo "To run training:"
echo "  ./cube_rl/train_3x3_l40.sh               # Run in background"
echo "  ./cube_rl/train_3x3_l40.sh --foreground  # Run in foreground"
echo "  ./cube_rl/train_3x3_l40.sh --foreground 20  # Quick test with 20 iterations"
echo "===================================================================="
