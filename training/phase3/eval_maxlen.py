#!/usr/bin/env python3
"""What does capping inference at a shorter max_len cost in accuracy?

The checkpoint was trained at 4096. Serving at 1500 truncates ~half the pairs,
which is a train/inference mismatch -- measure it rather than assume it is free.
Evaluated on the strict (both-unseen) test subset.
"""
import json, os, sys
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import numpy as np, torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from scipy.stats import pearsonr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import PairTable, Collator, BucketSampler
from model import ResumeJDScorer

HERE = os.path.dirname(os.path.abspath(__file__))
RUN = os.path.join(HERE, "runs/phase3_seed42")
ck = torch.load(os.path.join(RUN, "best.pt"), weights_only=False)
cfg = ck["config"]; A = cfg["aspects"]
tok = AutoTokenizer.from_pretrained(cfg["encoder"])
model = ResumeJDScorer(cfg["encoder"], tok.cls_token_id, tok.sep_token_id, tok.pad_token_id,
                       np.array(ck["label_mean"]), a_dim=cfg["a_dim"], hidden=cfg["hidden"],
                       dropout=cfg["dropout"], n_train_layers=cfg["n_train_layers"],
                       use_rel_logit=cfg["use_rel_logit"]).cuda()
model.load_state_dict(ck["model"]); model.eval()

ds = PairTable(os.path.join(cfg["data_dir"], "test.parquet"), A, cfg["missing_policy"])
strict = ds.t.column("strict_eval").to_numpy(zero_copy_only=False).astype(bool)
ds = ds.subset(np.where(strict)[0])
print(f"test strict subset: {len(ds):,} pairs\n")


@torch.no_grad()
def run(ml):
    ld = DataLoader(ds, batch_sampler=BucketSampler(ds.approx, 32, False, 42),
                    collate_fn=Collator(tok, ml), num_workers=3)
    P, Y = [], []
    for ids, am, y in ld:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            yh = model(ids.cuda(), am.cuda())
        P.append(yh.float().clamp(1, 5).cpu().numpy()); Y.append(y.numpy())
    return np.concatenate(P), np.concatenate(Y)


out = {}
for ml in (4096, 2048, 1500, 1024):
    P, Y = run(ml)
    mse, r = [], []
    for t in range(4):
        m = np.isfinite(Y[:, t])
        mse.append(float(((P[m, t] - Y[m, t]) ** 2).mean()))
        r.append(float(pearsonr(P[m, t], Y[m, t])[0]))
    out[ml] = {"mse": mse, "pearson": r}
    print(f"max_len={ml:5d}  mean MSE {np.mean(mse):.4f}  mean Pearson {np.mean(r):.4f}")

base = out[4096]
print(f"\n{'max_len':>8s}{'mean MSE':>11s}{'vs 4096':>10s}{'mean r':>9s}{'vs 4096':>10s}")
for ml, v in out.items():
    print(f"{ml:>8d}{np.mean(v['mse']):>11.4f}{np.mean(v['mse'])-np.mean(base['mse']):>+10.4f}"
          f"{np.mean(v['pearson']):>9.4f}{np.mean(v['pearson'])-np.mean(base['pearson']):>+10.4f}")

print(f"\nper-aspect Pearson")
print(f"{'aspect':24s}" + "".join(f"{f'ml={m}':>12s}" for m in out))
for t, a in enumerate(A):
    print(f"{a:24s}" + "".join(f"{out[m]['pearson'][t]:>12.4f}" for m in out))
json.dump({str(k): v for k, v in out.items()}, open(os.path.join(RUN, "maxlen_ablation.json"), "w"), indent=2)
print(f"\nwrote {RUN}/maxlen_ablation.json")
