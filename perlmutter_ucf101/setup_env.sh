#!/usr/bin/env bash
set -euo pipefail

module load pytorch

VENV_DIR="$HOME/venv_videomae"
python -m venv --system-site-packages "$VENV_DIR"
source "$VENV_DIR/bin/activate"

python -m pip install gdown yacs iopath portalocker termcolor tabulate protobuf
python -m pip install --no-deps timm==0.4.12 einops decord tensorboardX fvcore

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"

python -c "import torch, decord, timm, einops, fvcore, tensorboardX, run_class_finetuning; print('Environment imports verified')"
