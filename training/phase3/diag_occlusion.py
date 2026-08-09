#!/usr/bin/env python3
"""Span-level occlusion: faithful by construction, no retraining required.

Delete one line/bullet at a time, re-score, and report the drop. Unlike
attention or gradient x input, this measures what the model actually does,
and it operates on spans a human can read rather than word-pieces.
"""
import os, sys, time
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import numpy as np, torch, pyarrow.parquet as pq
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
resume, jd = t.column("resume_text")[i].as_py(), t.column("jd_text")[i].as_py()


@torch.no_grad()
def score(rs, jd_):
    e = tok([rs], [jd_], truncation="longest_first", max_length=1024,
            padding=True, return_tensors="pt")
    with torch.autocast(dev, dtype=torch.bfloat16, enabled=(dev == "cuda")):
        y = m(e["input_ids"].to(dev), e["attention_mask"].to(dev))
    return y[0].float().clamp(1, 5).cpu().numpy()


lines = [l for l in resume.split("\n") if len(l.strip()) > 15]
print(f"resume has {len(lines)} substantive lines; occluding one at a time\n")
base = score(resume, jd)
print(f"baseline scores: " + "  ".join(f"{a[:12]}={v:.2f}" for a, v in zip(A, base)))

t0 = time.time()
deltas = []
for k, ln in enumerate(lines):
    ablated = "\n".join(x for x in resume.split("\n") if x != ln)
    deltas.append(base - score(ablated, jd))
deltas = np.array(deltas)
print(f"{len(lines)} forwards in {time.time()-t0:.1f}s "
      f"({(time.time()-t0)/len(lines)*1000:.0f} ms each)\n")

for k, a in enumerate(A):
    order = np.argsort(-np.abs(deltas[:, k]))[:5]
    print(f"--- {a}  (baseline {base[k]:.2f}) ---")
    for q in order:
        print(f"   {deltas[q,k]:+.3f}   {lines[q].strip()[:96]}")
    print()

spread = np.abs(deltas).max(0) / (np.abs(deltas).mean(0) + 1e-9)
print("max/mean |delta| per aspect (how peaked the explanation is):")
for a, s in zip(A, spread):
    print(f"  {a:24s}{s:>7.2f}")
