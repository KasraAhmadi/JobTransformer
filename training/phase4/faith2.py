#!/usr/bin/env python3
"""Is the weak faithfulness ratio the explanation's fault or the test's?

[MASK] is itself an out-of-distribution edit: it perturbs every contextualised
hidden state, so masking RANDOM tokens already moves the prediction a lot and
the denominator is inflated. Compare three protocols, and use Phase 3 (whose
attention was exactly uniform, so top-k IS random) as the null baseline.
"""
import os, sys
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import numpy as np, torch, pyarrow.parquet as pq
from transformers import AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from model import ResumeJDScorer as M4
sys.path.insert(0, os.path.join(HERE, "..", "phase3"))

N_PAIRS = 120
dev = "cuda"


def load(kind):
    if kind == "phase4":
        ck = torch.load(os.path.join(HERE, "runs/phase4_seed42/best.pt"),
                        weights_only=False)
        c = ck["config"]
        tk = AutoTokenizer.from_pretrained(c["encoder"])
        m = M4(c["encoder"], tk.cls_token_id, tk.sep_token_id, tk.pad_token_id,
               np.array(ck["label_mean"]), a_dim=c["a_dim"], hidden=c["hidden"],
               dropout=c["dropout"], n_train_layers=c["n_train_layers"],
               use_rel_logit=c["use_rel_logit"], attn=c["attn"], center=c["center_pooler"],
               temperature=c["temperature"], score_init=c["score_init"]).to(dev).eval()
        m.load_state_dict(ck["model"])
        return m, tk, c
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "p3model", os.path.join(HERE, "..", "phase3", "model.py"))
    p3 = importlib.util.module_from_spec(spec); spec.loader.exec_module(p3)
    ck = torch.load(os.path.join(HERE, "..", "phase3/runs/phase3_seed42/best.pt"),
                    weights_only=False)
    c = ck["config"]
    tk = AutoTokenizer.from_pretrained(c["encoder"])
    m = p3.ResumeJDScorer(c["encoder"], tk.cls_token_id, tk.sep_token_id, tk.pad_token_id,
                          np.array(ck["label_mean"]), a_dim=c["a_dim"], hidden=c["hidden"],
                          dropout=c["dropout"], n_train_layers=c["n_train_layers"],
                          use_rel_logit=c["use_rel_logit"]).to(dev).eval()
    m.load_state_dict(ck["model"])
    return m, tk, c


def attn_maps(m, ids, am, kind):
    if kind == "phase4":
        y, aR, aJ, mR, mJ = m(ids, am, return_attn=True)
        return y.float(), aR.float(), aJ.float(), mR, mJ
    # Phase 3 never returned the maps; recompute them exactly as its Pooler does
    H = m.backbone(input_ids=ids, attention_mask=am).last_hidden_state
    sep = (ids == m.sep_id).long(); seg = sep.cumsum(1) - sep
    sp = (ids == m.cls_id) | (ids == m.sep_id) | (ids == m.pad_id)
    v = am.bool() & ~sp
    mR, mJ = v & (seg == 0), v & (seg == 1)
    out = []
    for pl, msk in ((m.pool_r, mR), (m.pool_j, mJ)):
        e = pl.score(torch.tanh(pl.proj(H))).transpose(1, 2)
        e = e.masked_fill(~msk.unsqueeze(1), -1e4)
        out.append((torch.softmax(e, -1) * msk.unsqueeze(1)).float())
    return m(ids, am).float(), out[0], out[1], mR, mJ


t = pq.ParquetFile(os.path.join(
    "/home/kasra_research/JobTransformer/training/data/processed", "test.parquet")).read(
    columns=["resume_text", "jd_text", "strict_eval"])
strict = t.column("strict_eval").to_numpy(zero_copy_only=False).astype(bool)
rows = np.random.default_rng(42).choice(np.where(strict)[0], N_PAIRS, replace=False)

print(f"{'model':8s}{'protocol':22s}{'d_top':>9s}{'d_rand':>9s}{'ratio':>8s}  verdict")
print("-" * 66)
for kind in ("phase3", "phase4"):
    m, tk, c = load(kind)
    MASK = tk.mask_token_id
    for proto, k in (("mask top-3", 3), ("mask top-10", 10), ("delete top-3", -3)):
        dt = dr = n = 0.0
        with torch.no_grad():
            for i in rows:
                e = tk([t.column("resume_text")[int(i)].as_py()],
                       [t.column("jd_text")[int(i)].as_py()],
                       truncation="longest_first", max_length=c["max_len"],
                       padding=True, return_tensors="pt")
                ids, am = e["input_ids"].to(dev), e["attention_mask"].to(dev)
                y0, aR, _, mR, _ = attn_maps(m, ids, am, kind)
                if mR.sum() < 20:
                    continue
                kk = abs(k)
                w = aR[0, 0].clone(); w[~mR[0]] = -1
                top = w.topk(kk).indices
                cand = torch.where(mR[0])[0]
                rnd = cand[torch.randperm(len(cand), device=dev)[:kk]]
                for tag, idx in (("t", top), ("r", rnd)):
                    if k > 0:
                        z = ids.clone(); z[0, idx] = MASK
                        a2 = am
                    else:                       # true deletion, no [MASK] artefact
                        keep = torch.ones(ids.shape[1], dtype=torch.bool, device=dev)
                        keep[idx] = False
                        z = ids[:, keep]; a2 = am[:, keep]
                    y1 = (m(z, a2) if kind == "phase3" else m(z, a2)).float()
                    d = (y1[0, 0] - y0[0, 0]).abs().item()
                    if tag == "t":
                        dt += d; n += 1
                    else:
                        dr += d
        r = (dt / n) / (dr / n) if n and dr > 0 else float("nan")
        print(f"{kind:8s}{proto:22s}{dt/max(n,1):>9.4f}{dr/max(n,1):>9.4f}{r:>8.2f}  "
              f"{'PASS' if r >= 2.0 else 'fail'}")
    del m; torch.cuda.empty_cache()
print("\n(requirement_coverage / resume segment only, 120 strict test pairs)")
print("Phase 3's attention was exactly uniform, so its 'top-3' is an arbitrary 3")
print("tokens -- its ratio is the null level the test bottoms out at.")
