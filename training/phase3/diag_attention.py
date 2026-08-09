#!/usr/bin/env python3
"""Is the pooler attention degenerate (uniform)?

Measures, per aspect and per segment:
  entropy / log(N)   1.0 == exactly uniform == mean pooling
  max / uniform      1.0 == no token favoured over any other
  top-10 mass        vs the 10/N a uniform map would give
  energy std         the ROOT CAUSE: softmax over N tokens is flat unless the
                     pre-softmax logits are spread by O(1) or more
"""
import json, os, sys
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import numpy as np, torch, pyarrow.parquet as pq
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import ResumeJDScorer

HERE = os.path.dirname(os.path.abspath(__file__))
RUN = os.path.join(HERE, "runs/phase3_seed42")
ck = torch.load(os.path.join(RUN, "best.pt"), weights_only=False, map_location="cpu")
cfg = ck["config"]; A = cfg["aspects"]
tok = AutoTokenizer.from_pretrained(cfg["encoder"])
dev = "cuda" if torch.cuda.is_available() else "cpu"

m = ResumeJDScorer(cfg["encoder"], tok.cls_token_id, tok.sep_token_id, tok.pad_token_id,
                   np.array(ck["label_mean"]), a_dim=cfg["a_dim"], hidden=cfg["hidden"],
                   dropout=cfg["dropout"], n_train_layers=cfg["n_train_layers"],
                   use_rel_logit=cfg["use_rel_logit"]).to(dev).eval()
m.load_state_dict(ck["model"])

# pick genuinely well-matched pairs: high requirement_coverage AND domain_alignment
t = pq.ParquetFile(os.path.join(cfg["data_dir"], "test.parquet")).read(
    columns=["resume_text", "jd_text", "requirement_coverage", "domain_alignment",
             "seniority_fit", "strict_eval"])
rc = t.column("requirement_coverage").to_numpy(zero_copy_only=False)
da = t.column("domain_alignment").to_numpy(zero_copy_only=False)
good = np.where((rc >= 4) & (da >= 4))[0][:8]
print(f"{len(good)} well-matched pairs (requirement_coverage>=4 and domain_alignment>=4)\n")


@torch.no_grad()
def analyse(i):
    r = t.column("resume_text")[int(i)].as_py()
    j = t.column("jd_text")[int(i)].as_py()
    enc = tok([r], [j], truncation="longest_first", max_length=1024,
              padding=True, return_tensors="pt")
    ids, am = enc["input_ids"].to(dev), enc["attention_mask"].to(dev)
    H = m.backbone(input_ids=ids, attention_mask=am).last_hidden_state
    sep = (ids == m.sep_id).long()
    seg = sep.cumsum(1) - sep
    special = (ids == m.cls_id) | (ids == m.sep_id) | (ids == m.pad_id)
    valid = am.bool() & ~special
    mR, mJ = valid & (seg == 0), valid & (seg == 1)
    y = m(ids, am)[0].clamp(1, 5).cpu().numpy()

    out = {}
    for seg_name, pooler, mask in (("resume", m.pool_r, mR), ("jd", m.pool_j, mJ)):
        e = pooler.score(torch.tanh(pooler.proj(H))).transpose(1, 2)   # (1,T,L)
        e_masked = e.masked_fill(~mask.unsqueeze(1), -1e4)
        a = torch.softmax(e_masked, -1) * mask.unsqueeze(1)
        N = int(mask.sum())
        rows = []
        for k in range(4):
            w = a[0, k][mask[0]].float()
            raw = e[0, k][mask[0]].float()          # energies BEFORE masking
            H_ = -(w * torch.log(w.clamp(min=1e-12))).sum().item()
            rows.append({
                "aspect": A[k], "N": N,
                "entropy_ratio": H_ / np.log(N),
                "max_over_uniform": (w.max().item() * N),
                "top10_mass": w.topk(min(10, N)).values.sum().item(),
                "top10_uniform": min(10, N) / N,
                "energy_std": raw.std().item(),
                "energy_range": (raw.max() - raw.min()).item()})
        out[seg_name] = rows
    return y, out


agg = {}
for idx, i in enumerate(good):
    y, out = analyse(i)
    if idx == 0:
        print(f"example pair (pred scores {[round(float(v),2) for v in y]}):")
        for seg_name in ("resume", "jd"):
            print(f"\n  {seg_name} segment (N={out[seg_name][0]['N']} tokens)")
            print(f"    {'aspect':24s}{'H/logN':>9s}{'max/unif':>10s}"
                  f"{'top10':>9s}{'(unif)':>9s}{'energy_std':>12s}{'range':>8s}")
            for r in out[seg_name]:
                print(f"    {r['aspect']:24s}{r['entropy_ratio']:>9.4f}{r['max_over_uniform']:>10.2f}"
                      f"{r['top10_mass']:>9.4f}{r['top10_uniform']:>9.4f}"
                      f"{r['energy_std']:>12.4f}{r['energy_range']:>8.3f}")
    for seg_name in ("resume", "jd"):
        for r in out[seg_name]:
            agg.setdefault((seg_name, r["aspect"]), []).append(r)

print(f"\n\n=== averaged over {len(good)} well-matched pairs ===")
print(f"{'segment':>8s}  {'aspect':24s}{'H/logN':>9s}{'max/unif':>10s}{'energy_std':>12s}")
for (seg_name, a), rs in agg.items():
    print(f"{seg_name:>8s}  {a:24s}"
          f"{np.mean([x['entropy_ratio'] for x in rs]):>9.4f}"
          f"{np.mean([x['max_over_uniform'] for x in rs]):>10.2f}"
          f"{np.mean([x['energy_std'] for x in rs]):>12.4f}")

print("\nH/logN == 1.0000 means the map is exactly uniform, i.e. the pooler has")
print("collapsed to plain mean pooling and carries no token-level information.")
json.dump({f"{s}|{a}": {k: float(np.mean([x[k] for x in rs]))
                        for k in ("entropy_ratio", "max_over_uniform", "energy_std")}
           for (s, a), rs in agg.items()},
          open(os.path.join(RUN, "attention_diag.json"), "w"), indent=2)
