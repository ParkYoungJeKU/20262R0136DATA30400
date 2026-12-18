# Which Product Are These Reviews About? — DATA304 Final Project

Given five reviews of one product, return the 10 most likely products out of a 50,000-item catalog (metric: Recall@10).
Best Kaggle score: **0.74327** (file `2022170324_final.csv`).

There are two ways to reproduce it. Both use the same command, `bash run_all.sh`.

| | What it does | Needs | Time |
| --- | --- | --- | --- |
| **B. Reproduce the submission** (recommended) | Downloads the trained models and intermediate files, then writes the submission | Python + the packages; **no GPU, no model download** | ~5 min |
| **A. Train everything from scratch** | Runs BM25, fine-tunes E5, fuses, trains DeBERTa-v3, re-ranks | One NVIDIA GPU with ≥24 GB and bf16 support | ~10.5 h |

B reproduces the Kaggle score of 0.74327 exactly. A re-trains every model; our own re-run of A scored 0.73995 (GPU non-determinism).

---

## 1. Get the code and the data

```bash
git clone https://github.com/ParkYoungJeKU/20262R0136DATA30400.git
cd 20262R0136DATA30400
```

Copy the three released data files into `data/project_release/` inside the repository:

```
20262R0136DATA30400/
├── data/project_release/catalog.json
├── data/project_release/train_gold.json
└── data/project_release/test_queries.json
```

`category_taxonomy.txt` is not used. The 18,000 / 2,000 train/validation split is already in the repository (`splits/split_seed42.json`).

> All paths are relative to the repository by default. To keep data elsewhere, set `PROJECT_ROOT` to a folder that contains `data/project_release/`; outputs then go to `$PROJECT_ROOT/repro/`.

## 2. Install the environment

Tested with **Python 3.10** on Linux (AWS SageMaker `ml.g6.2xlarge`, NVIDIA L4 24 GB, driver supporting CUDA 13.0).

```bash
python3.10 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

`requirements.txt` pins every version. Notes:

1. **torch 2.14.1 from PyPI is the CUDA 13.0 build** and needs an NVIDIA driver ≥ 580. With an older driver, install the CUDA 12.6 build first, then the rest:
   ```bash
   pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
   pip install -r requirements.txt
   ```
   For option B on a machine without a GPU, the CPU build is enough: `--index-url https://download.pytorch.org/whl/cpu`.
2. **transformers 5.20.2 is the last release that supports Python 3.10.** Do not upgrade it.
3. **protobuf must stay at 7.36.2.** sentencepiece 0.2.3 (needed by the DeBERTa-v3 tokenizer) fails with
   `Runtime version cannot be older than the linked gencode version` if an older protobuf is installed.

Check the install:

```bash
python -c "import torch, transformers; print(torch.__version__, transformers.__version__, torch.cuda.is_available())"
```

---

## 3. Option B — reproduce the submission (~5 min)

**Step 1. Download `repro_bundle.zip` (2.2 GB)** from the Google Drive folder:
https://drive.google.com/drive/folders/1BdnbpGp6zlYcUiieBwDRDjBUkI7BZ8vM?usp=sharing

Download it in a browser, or from the command line (plain `wget`/`curl` fail on large Drive files):

```bash
pip install gdown
gdown --folder https://drive.google.com/drive/folders/1BdnbpGp6zlYcUiieBwDRDjBUkI7BZ8vM
```

**Step 2. Unzip it into the repository** (run from the repository root; adjust the zip path if it was saved elsewhere):

```bash
python -m zipfile -e repro_bundle.zip .          # or: unzip repro_bundle.zip
mkdir -p repro
cp -r repro_bundle/ckpt repro_bundle/outputs repro/
```

**Step 3. Check that the files are in place:**

```bash
ls repro/ckpt                                   # ce_v3.pt  e5_ft.pt
ls repro/outputs/test_ce_parts_K30 | wc -l      # 20
```

**Step 4. Run:**

```bash
bash run_all.sh
```

Every stage finds its outputs and skips the work: the logs print `outputs exist, skipping`, and no model is downloaded or loaded. The last line is

```
ALL DONE -> <repository>/repro/outputs/2022170324_final.csv
```

**Step 5. Verify.**

1. `repro/outputs/2022170324_final.csv` has the header `query_id,item_id_1,...,item_id_10` and 19,859 lines (19,858 queries + header).
2. `repro/outputs/ce.log` shows the validation Recall@10 used to pick the re-ranking depth: about `0.7045` without re-ranking and `0.726` at `K=30`.
3. Submitting the file to Kaggle gives **0.74327**.

---

## 4. Option A — train everything from scratch (~10.5 h on one L4)

Requirements: one NVIDIA GPU with **≥ 24 GB** memory and **compute capability ≥ 8.0** (bf16; e.g. A100, A10, L4, RTX 30/40). Peak memory was 17.8 GB (E5) and 14.4 GB (DeBERTa). Lower batch sizes change the results, because E5 uses the other items in each batch as negatives. About 15 GB of free disk space is needed. The two pre-trained models (`intfloat/e5-large-v2`, `microsoft/deberta-v3-base`) are downloaded from Hugging Face automatically; no login is needed.

Start from a repository **without** a `repro/` folder (delete it if option B was run), then:

```bash
bash run_all.sh
```

| Script | Output (in `repro/`) | Time |
| --- | --- | --- |
| `src/bm25.py` | `outputs/val_top300_bm25.npy`, `outputs/test_top300_bm25.npy` | ~5 min |
| `src/dense_e5.py` | `ckpt/e5_ft.pt`, `outputs/{val,test}_top300_e5.npy`, `outputs/train_top50_e5.npy` | ~2.3 h |
| `src/hybrid.py` | `outputs/{val,test}_top300_hybrid.npy` | ~1 min |
| `src/rerank_ce.py` | `ckpt/ce_v3.pt`, `outputs/2022170324_final.csv` | ~8 h |

Long loops save their state (each E5 epoch, every 200 cross-encoder steps, every 1,000 test queries). If the run is interrupted, run `bash run_all.sh` again and it continues where it stopped. Progress is written to `repro/outputs/{bm25,e5,hybrid,ce}.log`.

Expected validation numbers (our re-run): BM25 R@10 0.436, E5 0.670, hybrid 0.694, after re-ranking 0.7285; Kaggle 0.73995.

---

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
| 2 Dense | `intfloat/e5-large-v2` | in-batch list-wise loss, bs 64, lr 1e-5, 3 epochs, grad clip 1.0 | each review encoded separately (192 tokens), averaged; item 256 tokens |
| Fusion | — | none | weighted RRF; $k$ and $w_{BM25}$ chosen on validation |
| 3 Re-rank | `microsoft/deberta-v3-base` | group softmax CE, 1 positive + 15 negatives from E5 train top-50, 1 epoch | 56 words per review + 180 words of item, 512 tokens |

All models are loaded with `dtype=torch.float32`: the DeBERTa-v3 checkpoint is stored in fp16, and training fp16 parameters with AdamW turns every weight into NaN after one step.

## Results (local validation = 2,000 held-out training instances)

| Configuration | Local R@10 | Kaggle R@10 |
| --- | --- | --- |
| BM25 | 0.4355 | 0.44707 |
| Contriever fine-tuned (dense) | 0.6020 | 0.60993 |
| E5-large-v2 fine-tuned (dense) | 0.6800 | 0.68617 |
| BM25 + E5 hybrid (RRF) | 0.7045 | 0.70409 |
| **Hybrid + DeBERTa-v3 cross-encoder (K=30)** | **0.7260** | **0.74327** |
| Same pipeline re-run from scratch with this repository (option A) | 0.7285 | 0.73995 |

## Case study

`python src/case_study.py` (after option A or B) lists validation queries where re-ranking rescued the gold item (success) or failed to (failure), with the gold item's rank at each stage and the item titles. It prints no review text.

## Reproducibility

`random`, `numpy` and `torch` are seeded with 42 in every stage, the data loader uses a seeded generator, and package versions are pinned. bf16 autocast on GPU can still cause small run-to-run differences, which is why option A differs slightly from the submission while option B reproduces it exactly.

## Troubleshooting

| Symptom | Cause and fix |
| --- | --- |
| `FileNotFoundError: .../data/project_release/catalog.json` | Data not copied to `data/project_release/` (or `PROJECT_ROOT` points elsewhere). See section 1. |
| Option B starts training (`[E5] epoch 1 ...` in the log) | Bundle files are not in `repro/ckpt` and `repro/outputs`. Stop the run and repeat option B, steps 2–3. |
| `Runtime version cannot be older than the linked gencode version` | `pip install protobuf==7.36.2` |
| `CUDA driver version is insufficient` | Driver older than 580: install the cu126 torch build (section 2). |
| CUDA out of memory | Option A needs a ≥24 GB GPU; close other processes using the GPU. |

## Pre-trained models and data rules

| Model | Pre-training / fine-tuning data | Amazon product data |
| --- | --- | --- |
| `intfloat/e5-large-v2` | CCPairs (Reddit, StackExchange, Wikipedia, scientific papers, Common Crawl, news); fine-tuned on NLI, MS MARCO, NQ | none in the disclosed training data (Amazon appears only as MTEB evaluation tasks) |
| `microsoft/deberta-v3-base` | general-domain pre-training (Wikipedia, BookCorpus, OpenWebText, CC-News, Stories) | none |

No external data is used, and no LLM is called anywhere in the pipeline. Only the provided files are read.

## Repository layout

```
run_all.sh               full pipeline (options A and B)
requirements.txt         pinned versions
splits/split_seed42.json 18,000 / 2,000 train/validation split (query IDs)
src/common.py            paths, loading, cleaning, split, Recall@K, submission writer
src/bm25.py              Stage 1
src/dense_e5.py          Stage 2
src/hybrid.py            RRF fusion
src/rerank_ce.py         Stage 3
src/case_study.py        per-stage ranks for the report's case study
```
