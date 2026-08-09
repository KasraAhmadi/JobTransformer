#!/usr/bin/env python3
"""Interpretability audit of the Phase 4 checkpoint.

  1. sanity      -- sums to 1, segments disjoint, no NaN
  2. entropy     -- vs the Phase 3 collapse (1.0000 = uniform)
  3. divergence  -- do the 4 aspects actually attend DIFFERENTLY? (pairwise JS)
  4. rendering   -- the top tokens, so a human can judge if they make sense
  5. faithfulness-- mask the top-3 vs 3 random tokens and compare |dy|.
                    Bar: ratio >= 2.0, or the highlights are decorative.
"""
import argparse, json, os, sys
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import numpy as np, torch, pyarrow.parquet as pq
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import ResumeJDScorer

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--run", default=os.path.join(HERE, "runs/phase4_seed42"))
ap.add_argument("--n-faith", type=int, default=300)
ap.add_argument("--n-render", type=int, default=3)
args = ap.parse_args()

ck = torch.load(os.path.join(args.run, "best.pt"), weights_only=False)
cfg = ck["config"]; A = cfg["aspects"]
tok = AutoTokenizer.from_pretrained(cfg["encoder"])
MASK_ID = tok.mask_token_id
dev = "cuda"
m = ResumeJDScorer(cfg["encoder"], tok.cls_token_id, tok.sep_token_id, tok.pad_token_id,
                   np.array(ck["label_mean"]), a_dim=cfg["a_dim"], hidden=cfg["hidden"],
                   dropout=cfg["dropout"], n_train_layers=cfg["n_train_layers"],
                   use_rel_logit=cfg["use_rel_logit"], attn=cfg["attn"],
                   center=cfg["center_pooler"], temperature=cfg["temperature"],
                   score_init=cfg["score_init"]).to(dev).eval()
m.load_state_dict(ck["model"])
print(f"checkpoint step {ck['step']:,}  val_mse {ck['val_mse']:.4f}  attn={cfg['attn']}\n")

t = pq.ParquetFile(os.path.join(cfg["data_dir"], "test.parquet")).read(
    columns=["resume_text", "jd_text", "strict_eval"] + A)
strict = t.column("strict_eval").to_numpy(zero_copy_only=False).astype(bool)
rc = t.column("requirement_coverage").to_numpy(zero_copy_only=False)
pool = np.where(strict)[0]
rng = np.random.default_rng(42)
sample = rng.choice(pool, min(args.n_faith, len(pool)), replace=False)


def encode(i):
    e = tok([t.column("resume_text")[int(i)].as_py()], [t.column("jd_text")[int(i)].as_py()],
            truncation="longest_first", max_length=cfg["max_len"], padding=True,
            return_tensors="pt")
    return e["input_ids"].to(dev), e["attention_mask"].to(dev)


def js(p, q, eps=1e-12):
    mm = 0.5 * (p + q)
    kl = lambda a, b: (a * (np.log(a + eps) - np.log(b + eps))).sum(-1)
    return 0.5 * kl(p, mm) + 0.5 * kl(q, mm)


# ---------------- 1-3: sanity, entropy, divergence ----------------
sums, ent, nnz, mx, jsd, ov, nan = [], [], [], [], [], 0.0, 0
with torch.no_grad():
    for i in sample:
        ids, am = encode(i)
        y, aR, aJ, mR, mJ = m(ids, am, return_attn=True)
        aR, aJ = aR.float(), aJ.float()
        nan += int(torch.isnan(aR).any() or torch.isnan(aJ).any())
        ov = max(ov, float((aR * aJ).sum(-1).abs().max()))
        for a_, msk in ((aR, mR), (aJ, mJ)):
            if msk.sum() < 2:
                continue
            w = a_[0][:, msk[0]]
            N = w.shape[-1]
            sums.append(w.sum(-1).cpu().numpy())
            e = -(w * w.clamp(min=1e-12).log()).sum(-1) / np.log(N)
            ent.append(e.cpu().numpy())
            nnz.append((w > 0).float().mean(-1).cpu().numpy())
            mx.append((w.max(-1).values * N).cpu().numpy())
        wr = aR[0][:, mR[0]].cpu().numpy()
        if wr.shape[-1] > 2:
            jsd.append([js(wr[p], wr[q]) for p in range(4) for q in range(p + 1, 4)])

sums = np.concatenate(sums); ent = np.stack(ent); nnz = np.stack(nnz); mx = np.stack(mx)
print("=" * 76)
print(f"1. SANITY  (n={len(sample)} strict test pairs)")
print(f"   attention sums to 1: min {sums.min():.6f} max {sums.max():.6f}  "
      f"{'OK' if np.allclose(sums, 1, atol=1e-4) else 'FAIL'}")
print(f"   segments disjoint (max |aR*aJ|): {ov:.2e}  {'OK' if ov < 1e-9 else 'FAIL'}")
print(f"   NaN maps: {nan}  {'OK' if nan == 0 else 'FAIL'}")

print(f"\n2. ENTROPY / SPARSITY   (Phase 3 was 1.0000 = uniform)")
print(f"   {'':22s}{'entropy':>10s}{'active tok':>12s}{'max/uniform':>13s}")
lbl = ["resume", "jd"]
for s in range(2):
    e_ = ent[s::2]; n_ = nnz[s::2]; x_ = mx[s::2]
    for k, a in enumerate(A):
        print(f"   {lbl[s]+' / '+a[:16]:22s}{e_[:,k].mean():>10.4f}"
              f"{100*n_[:,k].mean():>11.1f}%{x_[:,k].mean():>13.1f}")

jsd = np.array(jsd)
pairs = [(p, q) for p in range(4) for q in range(p + 1, 4)]
print(f"\n3. INTER-ASPECT DIVERGENCE of the resume map (0 = all aspects identical)")
for k, (p, q) in enumerate(pairs):
    print(f"   {A[p][:20]:22s} vs {A[q][:20]:22s} {jsd[:,k].mean():.4f}")
print(f"   {'MEAN pairwise JS':45s} {jsd.mean():.4f}   (ln2={np.log(2):.4f} is the max)")

# ---------------- 4: render ----------------
print("\n" + "=" * 76)
print("4. TOP TOKENS on well-matched pairs\n")
good = [i for i in pool if rc[i] >= 4][:args.n_render]
with torch.no_grad():
    for i in good:
        ids, am = encode(i)
        y, aR, aJ, mR, mJ = m(ids, am, return_attn=True)
        toks = [tok.decode([int(x)]) for x in ids[0]]
        print(f"  pair row {i}  pred " + " ".join(
            f"{a[:9]}={v:.2f}" for a, v in zip(A, y[0].float().clamp(1, 5).tolist())))
        for k, a in enumerate(A):
            for nm, w_, msk in (("R", aR, mR), ("J", aJ, mJ)):
                if msk.sum() < 2:
                    continue
                w = w_[0, k].float().clone(); w[~msk[0]] = -1
                top = w.topk(min(8, int(msk.sum()))).indices
                s = ", ".join(f"{toks[q].strip()}" for q in top if toks[q].strip())
                print(f"     {a[:20]:21s} {nm}: {s[:78]}")
        print()

# ---------------- 5: faithfulness ----------------
print("=" * 76)
print(f"5. FAITHFULNESS  mask top-3 vs 3 random, bar = ratio >= 2.0\n")
d_top = np.zeros((4, 2)); d_rnd = np.zeros((4, 2)); cnt = np.zeros((4, 2))
with torch.no_grad():
    for i in sample[:200]:
        ids, am = encode(i)
        y0, aR, aJ, mR, mJ = m(ids, am, return_attn=True)
        y0 = y0.float()
        for si, (a_, msk) in enumerate(((aR, mR), (aJ, mJ))):
            if msk.sum() < 4:
                continue
            for k in range(4):
                w = a_[0, k].float().clone(); w[~msk[0]] = -1
                top = w.topk(3).indices
                cand = torch.where(msk[0])[0]
                rnd = cand[torch.randperm(len(cand), device=dev)[:3]]
                for mode, idxs in (("top", top), ("rnd", rnd)):
                    z = ids.clone(); z[0, idxs] = MASK_ID
                    y1 = m(z, am).float()
                    dd = (y1[0, k] - y0[0, k]).abs().item()
                    if mode == "top":
                        d_top[k, si] += dd; cnt[k, si] += 1
                    else:
                        d_rnd[k, si] += dd
print(f"   {'aspect':22s}{'seg':>5s}{'d_top':>9s}{'d_random':>10s}{'ratio':>8s}  verdict")
n_pass = 0
for k, a in enumerate(A):
    for si, nm in enumerate(("res", "jd")):
        if cnt[k, si] == 0:
            continue
        dt, dr = d_top[k, si] / cnt[k, si], d_rnd[k, si] / cnt[k, si]
        r = dt / dr if dr > 0 else float("inf")
        n_pass += r >= 2.0
        print(f"   {a:22s}{nm:>5s}{dt:>9.4f}{dr:>10.4f}{r:>8.2f}  "
              f"{'PASS' if r >= 2.0 else 'fail'}")
print(f"\n   {n_pass}/8 pass the 2.0 bar")
json.dump({"entropy_resume": ent[0::2].mean(0).tolist(), "entropy_jd": ent[1::2].mean(0).tolist(),
           "active_frac_resume": nnz[0::2].mean(0).tolist(),
           "js_mean": float(jsd.mean()), "faithfulness_pass": int(n_pass)},
          open(os.path.join(args.run, "interpret.json"), "w"), indent=2)
print(f"\nwrote {args.run}/interpret.json")
