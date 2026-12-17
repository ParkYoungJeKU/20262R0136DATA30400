"""Shared utilities: paths, seeds, data loading, cleaning, split, metric, submission."""
import html
import json
import os
import random
import re
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------- paths
ROOT = Path(os.environ.get("PROJECT_ROOT", "/home/ec2-user/SageMaker/final_project"))
DATA = Path(os.environ.get("DATA_DIR", ROOT / "data" / "project_release"))
OUT = Path(os.environ.get("OUT_DIR", ROOT / "repro" / "outputs"))
CKPT = Path(os.environ.get("CKPT_DIR", ROOT / "repro" / "ckpt"))
SPLIT_FILE = Path(os.environ.get("SPLIT_FILE", ROOT / "data" / "split_seed42.json"))
STUDENT_ID = os.environ.get("STUDENT_ID", "studentID")
OUT.mkdir(parents=True, exist_ok=True)
CKPT.mkdir(parents=True, exist_ok=True)

SEED = 42


def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:          # CPU-only stages (BM25, hybrid) do not need torch
        pass


def log(msg: str, name: str = "run"):
    import time
    line = time.strftime("%m-%d %H:%M:%S ") + msg
    print(line, flush=True)
    with open(OUT / f"{name}.log", "a") as f:
        f.write(line + "\n")


# ---------------------------------------------------------------- loading
def load_json(path: Path):
    """Reads a JSON array/object, or JSON Lines as a fallback."""
    with open(path) as f:
        try:
            return json.load(f)
        except json.JSONDecodeError:
            f.seek(0)
            return [json.loads(line) for line in f if line.strip()]


_TAG = re.compile(r"<[^>]+>")
_VIDEO = re.compile(r"\[\[VIDEOID:[^\]]*\]\]")
_SPACE = re.compile(r"\s+")


def clean(text) -> str:
    """Removes HTML tags and [[VIDEOID:...]] tokens, restores entities, collapses spaces."""
    if text is None:
        return ""
    if isinstance(text, (list, tuple)):
        text = " ".join(str(t) for t in text if t)
    text = html.unescape(str(text))
    text = _VIDEO.sub(" ", text)
    text = _TAG.sub(" ", text)
    return _SPACE.sub(" ", text).strip()


def review_list(inst) -> list:
    """The five review texts of one instance, cleaned."""
    return [clean(r.get("text", "") if isinstance(r, dict) else r) for r in inst["reviews"]]


def doc_text(item) -> str:
    """title + store + features + description; empty fields skipped."""
    parts = [clean(item.get(k)) for k in ("title", "store", "features", "description")]
    return " ".join(p for p in parts if p)


def load_all():
    """Returns catalog ids/texts, id->index map, train instances, test instances."""
    catalog = load_json(DATA / "catalog.json")
    if isinstance(catalog, dict):  # {item_id: {...}}
        catalog = [{"item_id": k, **v} for k, v in catalog.items()]
    doc_ids = [str(it["item_id"]) for it in catalog]
    doc_texts = [doc_text(it) for it in catalog]
    id2idx = {d: i for i, d in enumerate(doc_ids)}
    train = load_json(DATA / "train_gold.json")
    test = load_json(DATA / "test_queries.json")
    return doc_ids, doc_texts, id2idx, train, test


def make_split(train):
    """18,000 / 2,000 split with seed 42. Reuses split_seed42.json when it exists."""
    n = len(train)
    qids = [str(t["query_id"]) for t in train]
    if SPLIT_FILE.exists():
        sp = load_json(SPLIT_FILE)
        val_key = next(k for k in sp if "val" in k.lower())
        val = sp[val_key]
        if len(val) and isinstance(val[0], (int, np.integer)):
            val_idx = np.array(val, dtype=int)
        else:
            pos = {q: i for i, q in enumerate(qids)}
            val_idx = np.array([pos[str(q)] for q in val], dtype=int)
    else:
        perm = np.random.RandomState(SEED).permutation(n)
        val_idx = np.sort(perm[:2000])
        SPLIT_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(SPLIT_FILE, "w") as f:
            json.dump({"train": [qids[i] for i in np.setdiff1d(np.arange(n), val_idx)],
                       "val": [qids[i] for i in val_idx]}, f)
    val_set = set(val_idx.tolist())
    tr_idx = np.array([i for i in range(n) if i not in val_set], dtype=int)
    return tr_idx, np.sort(val_idx)


def setup():
    """Everything the stages share."""
    set_seed()
    doc_ids, doc_texts, id2idx, train, test = load_all()
    tr_idx, val_idx = make_split(train)
    tr_inst = [train[i] for i in tr_idx]
    val_inst = [train[i] for i in val_idx]
    return dict(
        doc_ids=doc_ids, doc_texts=doc_texts, id2idx=id2idx,
        tr_inst=tr_inst, val_inst=val_inst, test_inst=test,
        tr_doc=np.array([id2idx[str(t["item_id"])] for t in tr_inst]),
        val_gold=np.array([id2idx[str(t["item_id"])] for t in val_inst]),
    )


# ---------------------------------------------------------------- metric / output
def recall_at(ranked: np.ndarray, gold: np.ndarray, ks=(10, 20, 50, 100, 300)) -> dict:
    out = {}
    for k in ks:
        if k <= ranked.shape[1]:
            out[f"R@{k}"] = round(float((ranked[:, :k] == gold[:, None]).any(1).mean()), 4)
    return out


def write_submission(top_idx: np.ndarray, test_inst, doc_ids, tag: str) -> Path:
    import pandas as pd
    rows = [[str(t["query_id"])] + [doc_ids[j] for j in top_idx[i, :10]] for i, t in enumerate(test_inst)]
    df = pd.DataFrame(rows, columns=["query_id"] + [f"item_id_{k}" for k in range(1, 11)])
    assert len(df) == len(test_inst) and df.iloc[:, 1:].notna().all().all()
    path = OUT / f"{STUDENT_ID}_final_{tag}.csv"
    df.to_csv(path, index=False)
    df.to_csv(OUT / f"{STUDENT_ID}_final.csv", index=False)
    return path
