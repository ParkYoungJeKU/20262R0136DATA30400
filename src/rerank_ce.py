"""Stage 3: DeBERTa-v3-base cross-encoder re-ranking (Search 3).

Input  : [CLS] first 56 words of each review joined by " | " [SEP] first 180 words of item [SEP], 512 tokens
Train  : group softmax cross-entropy, 1 positive + 15 negatives sampled from E5 train top-50
Infer  : re-rank the top-K hybrid candidates (K picked on validation among 10/20/30)
Output : ckpt/ce_v3.pt, <STUDENT_ID>_final.csv
Long steps save progress (every 200 train steps, every 1,000 test queries) and resume when re-run.
"""
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

from common import CKPT, OUT, SEED, log, recall_at, review_list, set_seed, setup, write_submission

NAME = "microsoft/deberta-v3-base"
Q_WORDS, D_WORDS, MAX_LEN = 56, 180, 512
BQ, GROUP, LR, EPOCHS, NEG_POOL, SAVE_EVERY = 8, 16, 2e-5, 1, 50, 200
K_GRID, CHUNK = (10, 20, 30), 1000


def qtext(inst):
    return " | ".join(" ".join(r.split()[:Q_WORDS]) for r in review_list(inst))


@torch.no_grad()
def ce_score(ce, tok, qtexts, cand, K, bs=128):
    """Q x K cross-encoder scores for the first K candidates of each query."""
    ce.eval()
    pairs = [(i, j) for i in range(len(qtexts)) for j in range(K)]
    out = np.zeros(len(pairs), dtype=np.float32)
    for s in range(0, len(pairs), bs):
        p = pairs[s:s + bs]
        b = tok([qtexts[i] for i, _ in p], [DOC[cand[i, j]] for i, j in p], padding=True,
                truncation="longest_first", max_length=MAX_LEN, return_tensors="pt").to("cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out[s:s + len(p)] = ce(**b).logits.float().squeeze(-1).cpu().numpy()
    return out.reshape(len(qtexts), K)


def rerank(cand, scores, K):
    head = np.take_along_axis(cand[:, :K], np.argsort(-scores[:, :K], axis=1), 1)
    return np.concatenate([head, cand[:, K:]], 1)


def train(ce, tok, tr_q, tr_doc, tr_top):
    ck = CKPT / "ce_v3_last.pt"
    rng, g = np.random.RandomState(SEED), torch.Generator()
    loader = DataLoader(list(range(len(tr_q))), batch_size=BQ, shuffle=True, generator=g, drop_last=True)
    opt = torch.optim.AdamW(ce.parameters(), lr=LR, weight_decay=0.01)
    total = len(loader) * EPOCHS
    sch = get_linear_schedule_with_warmup(opt, int(total * 0.1), total)
    ce.gradient_checkpointing_enable()
    start_ep, start_step, run = 1, 0, 0.0
    if ck.exists():
        st = torch.load(ck, map_location="cuda", weights_only=False)
        ce.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sch.load_state_dict(st["sch"])
        rng.set_state(st["rng"]); start_ep, start_step, run = st["ep"], st["step"], st["run"]
        log(f"[CE] resume epoch {start_ep} step {start_step}", "ce")
    for ep in range(start_ep, EPOCHS + 1):
        g.manual_seed(SEED + ep)
        ce.train(); t0, done = time.time(), 0
        for step, idx in enumerate(loader):
            if ep == start_ep and step < start_step:
                continue
            qs, ds = [], []
            for i in idx.tolist():
                pool = [x for x in tr_top[i, :NEG_POOL] if x != tr_doc[i]]
                for x in [tr_doc[i], *rng.choice(pool, GROUP - 1, replace=False)]:
                    qs.append(tr_q[i]); ds.append(DOC[x])
            b = tok(qs, ds, padding=True, truncation="longest_first", max_length=MAX_LEN, return_tensors="pt").to("cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = ce(**b).logits.view(len(idx), GROUP).float()
            loss = F.cross_entropy(logits, torch.zeros(len(idx), dtype=torch.long, device="cuda"))
            if not torch.isfinite(loss):
                raise RuntimeError(f"nan loss at epoch {ep} step {step+1}")
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(ce.parameters(), 1.0)
            opt.step(); sch.step()
            run += loss.item(); done += 1
            if (step + 1) % 50 == 0:
                log(f"  epoch {ep} step {step+1}/{len(loader)} loss {run/(step+1):.4f} "
                    f"{(time.time()-t0)/done:.2f}s/step", "ce")
            if (step + 1) % SAVE_EVERY == 0:
                torch.save({"model": ce.state_dict(), "opt": opt.state_dict(), "sch": sch.state_dict(),
                            "rng": rng.get_state(), "ep": ep, "step": step + 1, "run": run}, ck)
        start_step, run = 0, 0.0
        torch.save({"model": ce.state_dict(), "opt": opt.state_dict(), "sch": sch.state_dict(),
                    "rng": rng.get_state(), "ep": ep + 1, "step": 0, "run": 0.0}, ck)
    ce.gradient_checkpointing_disable()
    torch.save(ce.state_dict(), CKPT / "ce_v3.pt")
    log("[CE] training done", "ce")


def main():
    global DOC
    d = setup()
    DOC = [" ".join(t.split()[:D_WORDS]) for t in d["doc_texts"]]
    set_seed()
    tok = ce = None
    def load():                                   # only when something must be scored or trained
        nonlocal tok, ce
        if ce is not None:
            return
        tok = AutoTokenizer.from_pretrained(NAME)
        ce = AutoModelForSequenceClassification.from_pretrained(NAME, num_labels=1, dtype=torch.float32).cuda()
        if (CKPT / "ce_v3.pt").exists():
            ce.load_state_dict(torch.load(CKPT / "ce_v3.pt", map_location="cuda"))
            log("[CE] loaded ckpt/ce_v3.pt (training skipped)", "ce")
        else:
            train(ce, tok, [qtext(t) for t in d["tr_inst"]], d["tr_doc"], np.load(OUT / "train_top50_e5.npy"))
    if not (CKPT / "ce_v3.pt").exists():
        load()

    # ---- choose K on validation
    val_c = np.load(OUT / "val_top300_hybrid.npy")
    f = OUT / "val_ce_scores_top30.npy"
    if f.exists():
        vs = np.load(f)
    else:
        load(); vs = ce_score(ce, tok, [qtext(t) for t in d["val_inst"]], val_c, max(K_GRID)); np.save(f, vs)
    res = {0: recall_at(val_c, d["val_gold"], ks=(10, 20, 50))}
    for K in K_GRID:
        res[K] = recall_at(rerank(val_c, vs, K), d["val_gold"], ks=(10, 20, 50))
    K_BEST = max(K_GRID, key=lambda k: res[k]["R@10"])
    log(f"[CE] val by K: {res} -> K={K_BEST}", "ce")

    # ---- test, 1,000 queries per saved part
    test_c = np.load(OUT / "test_top300_hybrid.npy")
    test_q = [qtext(t) for t in d["test_inst"]]
    parts = OUT / f"test_ce_parts_K{K_BEST}"; parts.mkdir(exist_ok=True)
    n = len(test_q)
    for s in range(0, n, CHUNK):
        p = parts / f"part_{s:05d}.npy"
        if p.exists():
            continue
        t = time.time(); load()
        np.save(p, ce_score(ce, tok, test_q[s:s + CHUNK], test_c[s:s + CHUNK], K_BEST))
        log(f"[CE] test {min(s + CHUNK, n)}/{n} ({(time.time()-t)/60:.1f} min)", "ce")
    ts = np.concatenate([np.load(parts / f"part_{s:05d}.npy") for s in range(0, n, CHUNK)])
    top = rerank(test_c, ts, K_BEST)
    path = write_submission(top, d["test_inst"], d["doc_ids"], f"hybrid_ce_v3_K{K_BEST}")
    log(f"[CE] submission saved: {path}", "ce")


if __name__ == "__main__":
    main()
