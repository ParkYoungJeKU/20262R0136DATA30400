"""Stage 2: E5-large-v2 bi-encoder fine-tuning with in-batch negatives (Search 2, list-wise loss).

Query vector = normalize(mean of normalized per-review embeddings)   ("C" method)
Loss         = cross-entropy over 20 x cosine similarities in the batch, duplicate items masked
Output       : ckpt/e5_ft.pt, val_top300_e5.npy, test_top300_e5.npy, train_top50_e5.npy
"""
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from common import CKPT, OUT, SEED, log, recall_at, review_list, set_seed, setup

NAME = "intfloat/e5-large-v2"
Q_LEN, D_LEN = 192, 256
BS, LR, EPOCHS, SCALE = 64, 1e-5, 3, 20.0


def mean_pool(h, mask):
    m = mask.unsqueeze(-1).to(h.dtype)
    return (h * m).sum(1) / m.sum(1).clamp(min=1e-9)


def embed(model, tok, texts, max_len):
    b = tok(texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to("cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        h = model(**b).last_hidden_state
    return F.normalize(mean_pool(h.float(), b["attention_mask"]), dim=-1)


@torch.no_grad()
def encode(model, tok, texts, max_len, bs=256):
    """Length-sorted batching; returns L2-normalized float32 tensor on CPU in input order."""
    model.eval()
    order = np.argsort([-len(t) for t in texts])
    out = torch.empty(len(texts), model.config.hidden_size)
    for s in range(0, len(texts), bs):
        idx = order[s:s + bs]
        out[idx] = embed(model, tok, [texts[i] for i in idx], max_len).cpu()
    return out


def query_vec(model, tok, insts):
    revs = [["query: " + r for r in review_list(t)] for t in insts]
    flat = [r for rs in revs for r in rs]
    e = encode(model, tok, flat, Q_LEN)
    out, p = [], 0
    for rs in revs:
        out.append(F.normalize(e[p:p + len(rs)].mean(0), dim=-1)); p += len(rs)
    return torch.stack(out)


@torch.no_grad()
def dense_search(q, d, topk, bs=1024):
    d = d.cuda()
    res = []
    for s in range(0, len(q), bs):
        res.append((q[s:s + bs].cuda() @ d.T).topk(topk, dim=1).indices.cpu())
    return torch.cat(res).numpy()


def train(model, tok, d):
    tr, tr_doc, docs = d["tr_inst"], d["tr_doc"], d["doc_texts"]
    tr_revs = [["query: " + r for r in review_list(t)] for t in tr]
    g = torch.Generator().manual_seed(SEED)                          # seeded once, as in the original run
    loader = DataLoader(list(range(len(tr))), batch_size=BS, shuffle=True, generator=g, drop_last=True)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    total = len(loader) * EPOCHS
    sch = get_linear_schedule_with_warmup(opt, int(total * 0.1), total)
    model.gradient_checkpointing_enable()
    start = 1
    last = CKPT / "e5_ft_last.pt"
    if last.exists():
        st = torch.load(last, map_location="cuda", weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sch.load_state_dict(st["sch"])
        start = st["ep"] + 1
        log(f"[E5] resume from epoch {start}", "e5")
    for ep in range(start, EPOCHS + 1):
        model.train(); t0, run = time.time(), 0.0
        for step, idx in enumerate(loader):
            idx = idx.tolist()
            flat = [r for i in idx for r in tr_revs[i]]
            n_rev = [len(tr_revs[i]) for i in idx]
            e = embed(model, tok, flat, Q_LEN)
            q = F.normalize(torch.stack([c.mean(0) for c in e.split(n_rev)]), dim=-1)
            dv = embed(model, tok, ["passage: " + docs[tr_doc[i]] for i in idx], D_LEN)
            logits = SCALE * q @ dv.T
            items = torch.tensor(tr_doc[idx], device="cuda")
            dup = (items[:, None] == items[None, :]) & ~torch.eye(len(idx), dtype=torch.bool, device="cuda")
            logits = logits.masked_fill(dup, float("-inf"))
            loss = F.cross_entropy(logits, torch.arange(len(idx), device="cuda"))
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sch.step()
            run += loss.item()
            if (step + 1) % 50 == 0:
                log(f"  epoch {ep} step {step+1}/{len(loader)} loss {run/(step+1):.4f} "
                    f"{(time.time()-t0)/(step+1):.2f}s/step", "e5")
        log(f"[E5] epoch {ep} loss {run/len(loader):.4f} {(time.time()-t0)/60:.1f} min", "e5")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sch": sch.state_dict(), "ep": ep}, last)
    model.gradient_checkpointing_disable()
    torch.save(model.state_dict(), CKPT / "e5_ft.pt")


def main():
    d = setup()
    if (OUT / "test_top300_e5.npy").exists() and (OUT / "train_top50_e5.npy").exists():
        log("[E5] outputs exist, skipping", "e5"); return
    set_seed()
    tok = AutoTokenizer.from_pretrained(NAME)
    model = AutoModel.from_pretrained(NAME, dtype=torch.float32).cuda()
    if (CKPT / "e5_ft.pt").exists():
        model.load_state_dict(torch.load(CKPT / "e5_ft.pt", map_location="cuda"))
        log("[E5] loaded ckpt/e5_ft.pt (training skipped)", "e5")
    else:
        train(model, tok, d)
    t = time.time()
    doc_emb = encode(model, tok, ["passage: " + x for x in d["doc_texts"]], D_LEN)
    val_top = dense_search(query_vec(model, tok, d["val_inst"]), doc_emb, 300)
    log(f"[E5] val {recall_at(val_top, d['val_gold'])}", "e5")
    np.save(OUT / "val_top300_e5.npy", val_top)
    np.save(OUT / "test_top300_e5.npy", dense_search(query_vec(model, tok, d["test_inst"]), doc_emb, 300))
    np.save(OUT / "train_top50_e5.npy", dense_search(query_vec(model, tok, d["tr_inst"]), doc_emb, 50))
    log(f"[E5] encoding + search {(time.time()-t)/60:.1f} min", "e5")


if __name__ == "__main__":
    main()
