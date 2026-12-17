"""Stage 1+2 fusion: weighted Reciprocal Rank Fusion of BM25 and E5 top-300 lists.

score(i) = w / (k + rank_BM25(i)) + (1 - w) / (k + rank_E5(i))
k and w are chosen on the validation split, then applied to test.
Output: val_top300_hybrid.npy, test_top300_hybrid.npy
"""
import numpy as np

from common import OUT, log, recall_at, setup

KS = [10, 30, 60, 100]
WS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]


def rrf(bm, de, k, w, topk=300):
    out = np.zeros((len(bm), topk), dtype=np.int64)
    ranks = np.arange(1, bm.shape[1] + 1)
    for i in range(len(bm)):
        ids = np.concatenate([bm[i], de[i]])
        sc = np.concatenate([w / (k + ranks), (1 - w) / (k + ranks)])
        u, inv = np.unique(ids, return_inverse=True)
        tot = np.bincount(inv, weights=sc)
        best = u[np.argsort(-tot, kind="stable")][:topk]
        out[i] = best
    return out


def main():
    d = setup()
    if (OUT / "test_top300_hybrid.npy").exists():
        log("[HYB] outputs exist, skipping", "hybrid"); return
    vb, ve = np.load(OUT / "val_top300_bm25.npy"), np.load(OUT / "val_top300_e5.npy")
    best = (-1, None, None)
    for k in KS:
        for w in WS:
            r = recall_at(rrf(vb, ve, k, w), d["val_gold"], ks=(10,))["R@10"]
            log(f"  k={k} w={w}: R@10 {r}", "hybrid")
            if r > best[0]:
                best = (r, k, w)
    _, k, w = best
    val_top = rrf(vb, ve, k, w)
    log(f"[HYB] best k={k} w={w} val {recall_at(val_top, d['val_gold'])}", "hybrid")
    np.save(OUT / "val_top300_hybrid.npy", val_top)
    tb, te = np.load(OUT / "test_top300_bm25.npy"), np.load(OUT / "test_top300_e5.npy")
    np.save(OUT / "test_top300_hybrid.npy", rrf(tb, te, k, w))
    log("[HYB] done", "hybrid")


if __name__ == "__main__":
    main()
