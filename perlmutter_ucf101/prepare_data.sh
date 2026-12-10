#!/usr/bin/env bash
set -euo pipefail

module load pytorch
source "$HOME/venv_videomae/bin/activate"

if [[ -z "${SCRATCH:-}" ]]; then
  echo "SCRATCH must be set to your Perlmutter scratch directory." >&2
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA_ROOT="$SCRATCH/data/UCF101"
SPLIT_ARCHIVE="$DATA_ROOT/UCF101TrainTestSplits-RecognitionTask.zip"
VIDEO_ARCHIVE="$DATA_ROOT/UCF101.rar"
SPLIT_URL="https://www.crcv.ucf.edu/data/UCF101/UCF101TrainTestSplits-RecognitionTask.zip"
VIDEO_URL="https://www.crcv.ucf.edu/data/UCF101/UCF101.rar"

mkdir -p "$DATA_ROOT" "$SCRATCH/ckpts"

if [[ ! -s "$VIDEO_ARCHIVE" ]]; then
  curl -fL --retry 3 "$VIDEO_URL" -o "$VIDEO_ARCHIVE"
fi
if [[ ! -s "$SPLIT_ARCHIVE" ]]; then
  curl -fL --retry 3 "$SPLIT_URL" -o "$SPLIT_ARCHIVE"
fi

unzip -o -q "$SPLIT_ARCHIVE" -d "$DATA_ROOT"

EXTRACT_TMP="$(mktemp -d "$SCRATCH/ucf101-extract.XXXXXX")"
EXTRACT_ENV="$EXTRACT_TMP/libarchive"
CONDA_LOADED=0
cleanup() {
  if [[ "$CONDA_LOADED" -eq 1 ]]; then
    module unload conda || true
  fi
  if [[ -d "$EXTRACT_TMP" ]]; then
    rm -rf -- "$EXTRACT_TMP"
  fi
}
trap cleanup EXIT

module load conda
CONDA_LOADED=1
conda create --yes --prefix "$EXTRACT_ENV" --channel conda-forge libarchive
if "$EXTRACT_ENV/bin/bsdtar" -xkf "$VIDEO_ARCHIVE" -C "$DATA_ROOT"; then
  extract_status=0
else
  extract_status=$?
fi
module unload conda
CONDA_LOADED=0
if [[ "$extract_status" -ne 0 ]]; then
  exit "$extract_status"
fi

python "$SCRIPT_DIR/make_lists.py"

CHECKPOINT="$SCRATCH/ckpts/checkpoint.pth"
if [[ ! -s "$CHECKPOINT" ]]; then
  gdown "https://drive.google.com/uc?id=1BHev4meNgKM0o_8DMRbuzAsKSP3IpQ3o" -O "$CHECKPOINT"
fi
echo "Data lists and pretrained checkpoint are ready."
