#!/usr/bin/env bash
# Full pipeline from raw data to the Kaggle submission file.
# Every stage skips work whose output already exists, so re-running continues where it stopped.
set -euo pipefail

export STUDENT_ID="${STUDENT_ID:-studentID}"          # <- your student ID (file name of the submission)
export PROJECT_ROOT="${PROJECT_ROOT:-/home/ec2-user/SageMaker/final_project}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$(dirname "$0")/src"
echo "python: $(${PYTHON:-python} -c "import sys; print(sys.executable)")"

"${PYTHON:-python}" bm25.py        # Stage 1  BM25 top-300                       (~5 min, CPU)
"${PYTHON:-python}" dense_e5.py    # Stage 2  E5-large-v2 fine-tuning + top-300   (~2.5 h, GPU)
"${PYTHON:-python}" hybrid.py      # Stage 1+2 weighted RRF                       (~1 min, CPU)
"${PYTHON:-python}" rerank_ce.py   # Stage 3  DeBERTa-v3 cross-encoder re-rank    (~8 h, GPU)
echo "ALL DONE"
