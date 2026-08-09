#!/usr/bin/env python3
"""Post-hoc read of the selected checkpoint.

Two things the Phase 3 table does not tell you:
  1. the JD-leakage estimate -- strict (resume AND jd unseen) vs the rest
  2. Pearson r and prediction spread, which expose mean-collapse that MSE hides
"""
import json, os, sys
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import numpy as np, torch, pyarrow.compute as pc
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from scipy.stats import pearsonr, spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import PairTable, Collator, BucketSampler
from model import ResumeJDScorer

HERE = os.path.dirname(os.path.abspath(__file__))
RUN = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "runs/phase3_seed42")
ck = torch.load(os.path.join(RUN, "best.pt"), weights_only=False)
cfg = ck["config"]; A = cfg["aspects"]
print(f"checkpoint step {ck['step']:,}  val_mse {ck['val_mse']:.4f}\n")

tok = AutoTokenizer.from_pretrained(cfg["encoder"])
model = ResumeJDScorer(cfg["encoder"], tok.cls_token_id, tok.sep_token_id, tok.pad_token_id,
                       np.array(ck["label_mean"]), a_dim=cfg["a_dim"], hidden=cfg["hidden"],
                       dropout=cfg["dropout"], n_train_layers=cfg["n_train_layers"],
                       use_rel_logit=cfg["use_rel_logit"]).cuda()
model.load_state_dict(ck["model"]); model.eval()
coll = Collator(tok, cfg["max_len"])


@torch.no_grad()
def predict(ds):
    ld = DataLoader(ds, batch_sampler=BucketSampler(ds.approx, 32, False, 42),
                    collate_fn=coll, num_workers=3)
    P, Y = [], []
    for ids, am, y in ld:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            yh = model(ids.cuda(), am.cuda())
        P.append(yh.float().clamp(1, 5).cpu().numpy()); Y.append(y.numpy())
    return np.concatenate(P), np.concatenate(Y)


def report(name, P, Y):
    print(f"--- {name}  (n={len(P):,}) ---")
    print(f"{'aspect':24s}{'MSE':>8s}{'MAE':>8s}{'pearson':>9s}{'spearman':>10s}"
          f"{'pred_std':>10s}{'gold_std':>10s}{'n':>8s}")
    out = {}
    for t, a in enumerate(A):
        m = np.isfinite(Y[:, t])
        p, g = P[m, t], Y[m, t]
        r = pearsonr(p, g)[0] if len(p) > 2 and p.std() > 0 else float("nan")
        rho = spearmanr(p, g).statistic if len(p) > 2 and p.std() > 0 else float("nan")
        out[a] = {"mse": float(((p - g) ** 2).mean()), "mae": float(np.abs(p - g).mean()),
                  "pearson": float(r), "spearman": float(rho),
                  "pred_std": float(p.std()), "gold_std": float(g.std()), "n": int(m.sum())}
        o = out[a]
        print(f"{a:24s}{o['mse']:>8.4f}{o['mae']:>8.4f}{o['pearson']:>9.4f}"
              f"{o['spearman']:>10.4f}{o['pred_std']:>10.4f}{o['gold_std']:>10.4f}{o['n']:>8,}")
    print(f"{'MEAN':24s}{np.mean([v['mse'] for v in out.values()]):>8.4f}"
          f"{np.mean([v['mae'] for v in out.values()]):>8.4f}"
          f"{np.mean([v['pearson'] for v in out.values()]):>9.4f}"
          f"{np.mean([v['spearman'] for v in out.values()]):>10.4f}\n")
    return out


res = {}
for split in ("val", "test"):
    ds = PairTable(os.path.join(cfg["data_dir"], f"{split}.parquet"), A, cfg["missing_policy"])
    strict = ds.t.column("strict_eval").to_numpy(zero_copy_only=False).astype(bool)
    s_idx = np.where(strict)[0]
    # size-matched sample of the seen-JD rows, so n does not confound the gap
    rng = np.random.default_rng(42)
    n_idx = rng.choice(np.where(~strict)[0], len(s_idx), replace=False)
    print(f"===== {split}: {len(s_idx):,} strict (both unseen) vs "
          f"{len(n_idx):,} sampled seen-JD rows =====")
    Ps, Ys = predict(ds.subset(s_idx))
    Pn, Yn = predict(ds.subset(n_idx))
    res[f"{split}_strict"] = report(f"{split} STRICT (resume+jd unseen)", Ps, Ys)
    res[f"{split}_seen"] = report(f"{split} seen-JD (size-matched)", Pn, Yn)

print("=" * 78)
print("JD-leakage estimate = strict MSE - seen MSE (positive means the headline")
print("number is optimistic because val/test JDs appeared in training)")
print(f"{'aspect':24s}{'val seen':>10s}{'val strict':>12s}{'delta':>9s}{'test delta':>12s}")
for a in A:
    vs, vt = res["val_seen"][a]["mse"], res["val_strict"][a]["mse"]
    ts, tt = res["test_seen"][a]["mse"], res["test_strict"][a]["mse"]
    print(f"{a:24s}{vs:>10.4f}{vt:>12.4f}{vt-vs:>+9.4f}{tt-ts:>+12.4f}")
json.dump(res, open(os.path.join(RUN, "strict_eval.json"), "w"), indent=2)
print(f"\nwrote {RUN}/strict_eval.json")
