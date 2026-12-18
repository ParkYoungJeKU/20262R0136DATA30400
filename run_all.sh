#!/usr/bin/env bash
# Full pipeline from raw data to the Kaggle submission file.
# Every stage skips work whose output already exists, so re-running continues where it stopped.
set -euo pipefail

REPO="$(cd "$(dirname "$0")" && pwd)"
export STUDENT_ID="${STUDENT_ID:-2022170324}"                       # file name of the submission
PROJECT_ROOT="$(cd "${PROJECT_ROOT:-$REPO}" && pwd)"                 # data/ and repro/ live here (default: this repo)
export PROJECT_ROOT
if [ -z "${PYTHON:-}" ]; then PYTHON="$(command -v python || command -v python3)"; fi
export PYTHON
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$REPO/src"
echo "python: $PYTHON | PROJECT_ROOT: $PROJECT_ROOT | STUDENT_ID: $STUDENT_ID"

"$PYTHON" bm25.py        # Stage 1  BM25 top-300                       (~5 min, CPU)
"$PYTHON" dense_e5.py    # Stage 2  E5-large-v2 fine-tuning + top-300   (~2.5 h, GPU)
"$PYTHON" hybrid.py      # Stage 1+2 weighted RRF                       (~1 min, CPU)
"$PYTHON" rerank_ce.py   # Stage 3  DeBERTa-v3 cross-encoder re-rank    (~8 h, GPU)
echo "ALL DONE -> $PROJECT_ROOT/repro/outputs/${STUDENT_ID}_final.csv"
