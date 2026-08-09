#!/usr/bin/env python3
"""Two questions:
 1. Does normalising H before the pooler restore a usable energy spread?
 2. Until a retrain happens, does gradient x input give a non-degenerate signal
    the UI can show instead?
"""
import os, sys
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import numpy as np, torch, torch.nn as nn, pyarrow.parquet as pq
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import ResumeJDScorer

HERE = os.path.dirname(os.path.abspath(__file__))
ck = torch.load(os.path.join(HERE, "runs/phase3_seed42/best.pt"),
                weights_only=False, map_location="cpu")
cfg = ck["config"]; A = cfg["aspects"]
tok = AutoTokenizer.from_pretrained(cfg["encoder"])
dev = "cuda" if torch.cuda.is_available() else "cpu"
m = ResumeJDScorer(cfg["encoder"], tok.cls_token_id, tok.sep_token_id, tok.pad_token_id,
                   np.array(ck["label_mean"]), a_dim=cfg["a_dim"], hidden=cfg["hidden"],
                   dropout=cfg["dropout"], n_train_layers=cfg["n_train_layers"],
                   use_rel_logit=cfg["use_rel_logit"]).to(dev).eval()
m.load_state_dict(ck["model"])

t = pq.ParquetFile(os.path.join(cfg["data_dir"], "test.parquet")).read(
    columns=["resume_text", "jd_text", "requirement_coverage", "domain_alignment"])
rc = t.column("requirement_coverage").to_numpy(zero_copy_only=False)
da = t.column("domain_alignment").to_numpy(zero_copy_only=False)
i = int(np.where((rc >= 4) & (da >= 4))[0][0])
r, j = t.column("resume_text")[i].as_py(), t.column("jd_text")[i].as_py()
enc = tok([r], [j], truncation="longest_first", max_length=1024, padding=True, return_tensors="pt")
ids, am = enc["input_ids"].to(dev), enc["attention_mask"].to(dev)
sep = (ids == m.sep_id).long(); seg = sep.cumsum(1) - sep
sp = (ids == m.cls_id) | (ids == m.sep_id) | (ids == m.pad_id)
valid = am.bool() & ~sp
mR, mJ = valid & (seg == 0), valid & (seg == 1)
toks = [tok.decode([int(x)]).strip() for x in ids[0]]

# ---------- 1. energy spread under different normalisations ----------
with torch.no_grad():
    H = m.backbone(input_ids=ids, attention_mask=am).last_hidden_state.float()
Hr = H[0][mR[0]]
ln = nn.LayerNorm(768).to(dev)          # untrained, just to show the scale effect
variants = {
    "as trained  tanh(proj(H))": Hr,
    "centred     H - mean":      Hr - Hr.mean(0),
    "LayerNorm(H)":              ln(Hr),
    "H / ||H||   (rms-scaled)":  Hr / Hr.norm(dim=1, keepdim=True).mean(),
}
print("energy spread across resume tokens, per aspect")
print(f"{'variant':32s}" + "".join(f"{a[:11]:>13s}" for a in A) + f"{'tanh sat.':>11s}")
for name, X in variants.items():
    with torch.no_grad():
        p = torch.tanh(m.pool_r.proj(X)); e = m.pool_r.score(p)
    print(f"{name:32s}" + "".join(f"{v:>13.4f}" for v in e.std(0).tolist())
          + f"{(p.abs() > 0.99).float().mean():>11.3f}")
print("\n'as trained' is exactly 0 because tanh is 100% saturated -> uniform softmax.\n")

# ---------- 2. gradient x input, available with no retraining ----------
print("=" * 78)
print("gradient x input attribution (no retraining needed)\n")
H2 = m.backbone(input_ids=ids, attention_mask=am).last_hidden_state.float()
H2.retain_grad()


def head_forward(Hin):
    zR = m.pool_r(Hin, mR); zJ = m.pool_j(Hin, mJ)
    f = torch.cat([zR, zJ, zR - zJ, zR * zJ], -1)
    if m.use_rel_logit:
        msk = am.unsqueeze(-1).to(Hin.dtype)
        pooled = (Hin * msk).sum(1) / msk.sum(1).clamp_min(1e-6)
        rel = m.full.classifier(m.full.drop(m.full.head(pooled)))
        f = torch.cat([f, rel.unsqueeze(1).expand(-1, 4, -1)], -1)
    return torch.stack([m.heads[k](f[:, k]).squeeze(-1) for k in range(4)], 1)


for k, a in enumerate(A):
    m.zero_grad(set_to_none=True)
    if H2.grad is not None:
        H2.grad = None
    y = head_forward(H2)
    y[0, k].backward(retain_graph=True)
    attr = (H2.grad[0] * H2[0]).sum(-1).abs()        # gradient x input, per token
    for name, msk in (("resume", mR[0]), ("jd", mJ[0])):
        w = attr[msk]
        w = w / w.sum()
        N = len(w)
        ent = -(w * w.clamp(min=1e-12).log()).sum().item() / np.log(N)
        top = w.topk(8).indices
        names = [toks[q] for q in torch.where(msk)[0][top]]
        print(f"{a:22s} {name:6s} H/logN={ent:.3f}  max/unif={w.max().item()*N:6.1f}  "
              f"top8: {', '.join(x for x in names if x)[:70]}")
    print()
