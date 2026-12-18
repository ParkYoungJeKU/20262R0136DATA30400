# Which Product Are These Reviews About? — DATA304 Final Project

Given five reviews of one product, return the 10 most likely products out of a 50,000-item catalog (metric: Recall@10).

## Method

```
5 reviews ──┬─► Stage 1  BM25 (binary query, k1=12, b=1.0)            top-300 ─┐
            │                                                                 ├─► weighted RRF ─► top-300 ─► Stage 3  DeBERTa-v3-base cross-encoder ─► top-10
            └─► Stage 2  E5-large-v2 bi-encoder, fine-tuned            top-300 ─┘                            (re-ranks the top-K, K chosen on validation)
                         (in-batch negatives, 20 x cosine, per-review encoding + mean)
```

| Stage | Model | Training | Key setting |
| --- | --- | --- | --- |
| 1 BM25 | — | none | sparse-matrix BM25, binary query weights, $k_1=12$, $b=1.0$ (grid-searched) |
| 2 Dense | `intfloat/e5-large-v2` | in-batch list-wise loss, bs 64, lr 1e-5, 3 epochs | each review encoded separately (192 tokens), averaged; item 256 tokens |
| Fusion | — | none | weighted RRF; $k$ and $w_{BM25}$ chosen on validation |
| 3 Re-rank | `microsoft/deberta-v3-base` | group softmax CE, 1 positive + 15 negatives from E5 train top-50, 1 epoch | 56 words per review + 180 words of item, 512 tokens |

## Results (local validation = 2,000 held-out training instances, seed 42)

| Configuration | Local R@10 | Kaggle R@10 |
| --- | --- | --- |
| BM25 | 0.4355 | 0.44707 |
| Contriever fine-tuned (dense) | 0.6020 | 0.60993 |
| E5-large-v2 fine-tuned (dense) | 0.6800 | 0.68617 |
| BM25 + E5 hybrid (RRF) | 0.7045 | 0.70409 |
| **Hybrid + DeBERTa-v3 cross-encoder (K=30)** | **0.7260** | **0.74327** |
| Same pipeline re-run from scratch with this repository (`run_all.sh`, option A) | 0.7285 | 0.73995 |

## Environment

AWS SageMaker `ml.g6.2xlarge` (NVIDIA L4 24 GB), kernel `conda_python3` (Python 3.10).

```bash
pip install -r requirements.txt
```

Every `from_pretrained` call loads weights as `float32`. The DeBERTa-v3 checkpoint is stored in fp16, and training fp16 parameters with AdamW turns every weight into NaN after one step.

## Data

Put the released files here (or set `PROJECT_ROOT` / `DATA_DIR`):

```
$PROJECT_ROOT/data/project_release/catalog.json
$PROJECT_ROOT/data/project_release/train_gold.json
$PROJECT_ROOT/data/project_release/test_queries.json
$PROJECT_ROOT/data/split_seed42.json      # from repro_bundle.zip (option B); if missing, a new seed-42 split is made
                                           # and local validation numbers will differ slightly
```

## Run

### A. Full reproduction from scratch (~10.5 h on one L4)

```bash
STUDENT_ID=<your_id> bash run_all.sh
```

| Script | Output | Time |
| --- | --- | --- |
| `src/bm25.py` | `val/test_top300_bm25.npy` | ~5 min |
| `src/dense_e5.py` | `ckpt/e5_ft.pt`, `val/test_top300_e5.npy`, `train_top50_e5.npy` | ~2.3 h |
| `src/hybrid.py` | `val/test_top300_hybrid.npy` | ~1 min |
| `src/rerank_ce.py` | `ckpt/ce_v3.pt`, `<STUDENT_ID>_final.csv` | ~8 h |

Outputs go to `$PROJECT_ROOT/repro/outputs` and `$PROJECT_ROOT/repro/ckpt`.
Each stage skips work whose output already exists, and long loops save progress (E5 every epoch, cross-encoder every 200 steps, test scoring every 1,000 queries). If a run is interrupted, run the same command again.

### B. Use the trained models and intermediate files (minutes)

1. Download `repro_bundle.zip` (2.2 GB) from [this Google Drive folder](https://drive.google.com/drive/folders/1BdnbpGp6zlYcUiieBwDRDjBUkI7BZ8vM?usp=sharing). It holds
   - `ckpt/e5_ft.pt`, `ckpt/ce_v3.pt`: the trained E5 and DeBERTa-v3 models,
   - `outputs/*.npy` and `outputs/test_ce_parts_K30/`: candidate lists and cross-encoder scores of every stage,
   - `split_seed42.json`: the 18,000 / 2,000 split used for all local numbers.
2. Unzip it and move the files into place:
   ```bash
   unzip repro_bundle.zip
   mkdir -p $PROJECT_ROOT/repro $PROJECT_ROOT/data
   mv repro_bundle/ckpt repro_bundle/outputs $PROJECT_ROOT/repro/
   cp repro_bundle/split_seed42.json $PROJECT_ROOT/data/
   ```
3. Run `STUDENT_ID=<your_id> bash run_all.sh`.

Every stage finds its output and skips the work, so the submission file is written in a few minutes. These are the files of the best submission, so option B reproduces the Kaggle score of 0.74327 exactly; option A re-trains every model and reached 0.73995 in our re-run.
To re-run a stage, delete its outputs; deleting everything except the split file reproduces the full training of option A.

## Case study

After `run_all.sh`, `python src/case_study.py` lists validation queries where re-ranking rescued the gold item (success) or failed to (failure), with the gold item's rank at each stage and the item titles. It prints no review text.

## Reproducibility

`random`, `numpy` and `torch` are seeded with 42 in every stage, data order uses `torch.Generator` seeded per epoch, and package versions are pinned. bf16 autocast on GPU can still cause small run-to-run differences.

## Pre-trained models and data rules

| Model | Pre-training / fine-tuning data | Amazon product data |
| --- | --- | --- |
| `intfloat/e5-large-v2` | CCPairs (Reddit, StackExchange, Wikipedia, papers, Common Crawl, news); fine-tuned on NLI, MS MARCO, NQ | none (Amazon appears only as MTEB evaluation tasks) |
| `microsoft/deberta-v3-base` | general-domain pre-training only | none |

No external data is used, and no LLM is called anywhere in the pipeline. Only the provided files are read.

## Repository layout

```
run_all.sh          full pipeline
requirements.txt    pinned versions
src/common.py       paths, loading, cleaning, split, Recall@K, submission writer
src/bm25.py         Stage 1
src/dense_e5.py     Stage 2
src/hybrid.py       RRF fusion
src/rerank_ce.py    Stage 3
src/case_study.py   per-stage ranks for the report's case study
```
