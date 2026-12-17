"""Case study helper: rank of the gold item at each stage for validation queries.

Prints item titles and ranks only (never review text), and lists
  success = gold outside the hybrid top 10 but in the top 3 after re-ranking
  failure = gold in the hybrid top 30 but outside the top 10 after re-ranking
Run after run_all.sh.
"""
import numpy as np

from common import OUT, load_json, DATA, setup

N_SHOW = 3


def rank(lst, g):
    w = np.where(lst == g)[0]
    return int(w[0]) + 1 if len(w) else None   # None = not in the list


def main():
    d = setup()
    titles = [it.get("title", "") for it in load_json(DATA / "catalog.json")]
    gold = d["val_gold"]
    bm, de = np.load(OUT / "val_top300_bm25.npy"), np.load(OUT / "val_top300_e5.npy")
    hyb, sc = np.load(OUT / "val_top300_hybrid.npy"), np.load(OUT / "val_ce_scores_top30.npy")
    K = sc.shape[1]
    ce = np.concatenate([np.take_along_axis(hyb[:, :K], np.argsort(-sc, 1), 1), hyb[:, K:]], 1)
    R = [[rank(x[i], gold[i]) for x in (bm, de, hyb, ce)] for i in range(len(gold))]

    def show(i, tag):
        r = ["-" if v is None else v for v in R[i]]
        print(f"[{tag}] {d['val_inst'][i]['query_id']} | rank BM25 {r[0]} / E5 {r[1]} / hybrid {r[2]} / re-rank {r[3]}")
        print(f"   gold : {titles[gold[i]][:90]}")
        print(f"   top-1: {titles[ce[i, 0]][:90]}")

    ok = [i for i, r in enumerate(R) if r[2] and r[2] > 10 and r[3] and r[3] <= 3]
    bad = [i for i, r in enumerate(R) if r[2] and r[2] <= K and (r[3] is None or r[3] > 10)]
    print(f"success candidates {len(ok)}, failure candidates {len(bad)}")
    for i in ok[:N_SHOW]:
        show(i, "success")
    for i in bad[:N_SHOW]:
        show(i, "failure")


if __name__ == "__main__":
    main()
