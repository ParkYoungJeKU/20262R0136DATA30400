"""Stage 1: BM25 (sparse-matrix implementation, binary query weighting, k1=12, b=1.0).

Output: val_top300_bm25.npy, test_top300_bm25.npy
"""
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer

from common import OUT, clean, log, recall_at, setup

K1, B, DEPTH = 12.0, 1.0, 300


def build_index(doc_texts):
    vec = CountVectorizer(lowercase=True, token_pattern=r"(?u)\b\w+\b", dtype=np.float32)
    tf = vec.fit_transform(doc_texts).tocsr()                       # N x V term counts
    n_doc = tf.shape[0]
    dl = np.asarray(tf.sum(1)).ravel()
    df = np.bincount(tf.indices, minlength=tf.shape[1])
    idf = np.log((n_doc - df + 0.5) / (df + 0.5) + 1.0).astype(np.float32)
    norm = K1 * (1 - B + B * dl / dl.mean())                         # per-document length term
    w = tf.copy()
    rows = np.repeat(np.arange(n_doc), np.diff(tf.indptr))
    w.data = idf[w.indices] * w.data * (K1 + 1) / (w.data + norm[rows])
    return vec, w.T.tocsr()                                          # V x N


def search(vec, wt, queries, depth=DEPTH, bs=500):
    """queries: list of strings (5 reviews joined). Binary query weights."""
    out = np.zeros((len(queries), depth), dtype=np.int64)
    for s in range(0, len(queries), bs):
        q = vec.transform(queries[s:s + bs])
        q.data[:] = 1.0                                              # binary: term present in any review
        sc = (q @ wt).toarray()
        top = np.argpartition(-sc, depth, axis=1)[:, :depth]
        order = np.argsort(-np.take_along_axis(sc, top, 1), axis=1)
        out[s:s + bs] = np.take_along_axis(top, order, 1)
    return out


def main():
    d = setup()
    if (OUT / "test_top300_bm25.npy").exists():
        log("[BM25] outputs exist, skipping", "bm25"); return
    vec, wt = build_index(d["doc_texts"])
    join = lambda inst: [" ".join(clean(r.get("text", "") if isinstance(r, dict) else r) for r in t["reviews"]) for t in inst]
    val_q, test_q = join(d["val_inst"]), join(d["test_inst"])
    val_top = search(vec, wt, val_q)
    log(f"[BM25] val {recall_at(val_top, d['val_gold'])}", "bm25")
    np.save(OUT / "val_top300_bm25.npy", val_top)
    np.save(OUT / "test_top300_bm25.npy", search(vec, wt, test_q))
    log("[BM25] done", "bm25")


if __name__ == "__main__":
    main()
