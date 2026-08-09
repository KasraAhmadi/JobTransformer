#!/usr/bin/env python3
"""CPU inference optimization: measure each lever, and check int8 accuracy.

This box: 2 physical cores (4 vCPU w/ HT), Intel Xeon 2.2 GHz, AVX-512 VNNI.
VNNI is why dynamic int8 quantization is the first thing to try here.
"""
import json, os, sys, time
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import numpy as np, torch, torch.nn as nn, pyarrow.parquet as pq
from transformers import AutoTokenizer
from scipy.stats import pearsonr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import PairTable, Collator, BucketSampler
from model import ResumeJDScorer
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
RUN = os.path.join(HERE, "runs/phase3_seed42")
ck = torch.load(os.path.join(RUN, "best.pt"), weights_only=False, map_location="cpu")
cfg = ck["config"]; A = cfg["aspects"]
tok = AutoTokenizer.from_pretrained(cfg["encoder"])

t = pq.ParquetFile(os.path.join(cfg["data_dir"], "val.parquet")).read_row_group(
    0, columns=["resume_text", "jd_text"])
res = t.column("resume_text").to_pylist()[:64]
jds = t.column("jd_text").to_pylist()[:64]


def build():
    m = ResumeJDScorer(cfg["encoder"], tok.cls_token_id, tok.sep_token_id, tok.pad_token_id,
                       np.array(ck["label_mean"]), a_dim=cfg["a_dim"], hidden=cfg["hidden"],
                       dropout=cfg["dropout"], n_train_layers=cfg["n_train_layers"],
                       use_rel_logit=cfg["use_rel_logit"])
    m.load_state_dict(ck["model"])
    return m.eval()


def latency(m, ml, iters=10):
    """Single pair, dynamic padding -- the online serving case."""
    ts = []
    for i in range(iters + 2):
        a, b = res[i % len(res)], jds[i % len(jds)]
        t0 = time.perf_counter()
        enc = tok([a], [b], truncation="longest_first", max_length=ml,
                  padding=True, return_tensors="pt")
        with torch.inference_mode():
            m(enc["input_ids"], enc["attention_mask"])
        if i >= 2:
            ts.append((time.perf_counter() - t0) * 1e3)
    return float(np.mean(ts)), float(np.percentile(ts, 90))


base = build()
rows = []
print(f"{'configuration':<44s}{'mean ms':>10s}{'p90 ms':>10s}{'speedup':>10s}")
print("-" * 74)

torch.set_num_threads(2)
m0, p0 = latency(base, 1500)
ref = m0
print(f"{'fp32, 2 threads, max_len 1500 (baseline)':<44s}{m0:>10.0f}{p0:>10.0f}{1.0:>9.2f}x")
rows.append(("fp32 2thr 1500", m0, p0))

torch.set_num_threads(4)
m1, p1 = latency(base, 1500)
print(f"{'fp32, 4 threads (hyperthreads), 1500':<44s}{m1:>10.0f}{p1:>10.0f}{ref/m1:>9.2f}x")
rows.append(("fp32 4thr 1500", m1, p1))

torch.set_num_threads(2)
m2, p2 = latency(base, 1024)
print(f"{'fp32, 2 threads, max_len 1024':<44s}{m2:>10.0f}{p2:>10.0f}{ref/m2:>9.2f}x")
rows.append(("fp32 2thr 1024", m2, p2))

# ---- dynamic int8 on all Linear layers (VNNI-accelerated) ----
qm = torch.ao.quantization.quantize_dynamic(build(), {nn.Linear}, dtype=torch.qint8)
m3, p3 = latency(qm, 1500)
print(f"{'int8 dynamic, 2 threads, 1500':<44s}{m3:>10.0f}{p3:>10.0f}{ref/m3:>9.2f}x")
rows.append(("int8 2thr 1500", m3, p3))

m4, p4 = latency(qm, 1024)
print(f"{'int8 dynamic, 2 threads, 1024':<44s}{m4:>10.0f}{p4:>10.0f}{ref/m4:>9.2f}x")
rows.append(("int8 2thr 1024", m4, p4))

torch.set_num_threads(4)
m5, p5 = latency(qm, 1024)
print(f"{'int8 dynamic, 4 threads, 1024':<44s}{m5:>10.0f}{p5:>10.0f}{ref/m5:>9.2f}x")
rows.append(("int8 4thr 1024", m5, p5))
torch.set_num_threads(2)

sz = lambda m: sum(p.numel() * p.element_size() for p in m.parameters()) / 1e6
print(f"\nmodel size: fp32 {sz(base):.0f} MB")

# ---- does int8 cost accuracy? ----
print("\n" + "=" * 74)
print("int8 accuracy check on 256 strict test pairs (max_len 1024)")
ds = PairTable(os.path.join(cfg["data_dir"], "test.parquet"), A, cfg["missing_policy"])
strict = ds.t.column("strict_eval").to_numpy(zero_copy_only=False).astype(bool)
ds = ds.subset(np.where(strict)[0][:256])


def predict(m, ml):
    ld = DataLoader(ds, batch_sampler=BucketSampler(ds.approx, 8, False, 42),
                    collate_fn=Collator(tok, ml), num_workers=2)
    P, Y = [], []
    with torch.inference_mode():
        for ids, am, y in ld:
            P.append(m(ids, am).float().clamp(1, 5).numpy()); Y.append(y.numpy())
    return np.concatenate(P), np.concatenate(Y)


out = {}
for name, mm in (("fp32", base), ("int8", qm)):
    t0 = time.time()
    P, Y = predict(mm, 1024)
    mse, r = [], []
    for i in range(4):
        k = np.isfinite(Y[:, i])
        mse.append(float(((P[k, i] - Y[k, i]) ** 2).mean()))
        r.append(float(pearsonr(P[k, i], Y[k, i])[0]))
    out[name] = {"mse": mse, "pearson": r, "pred": P}
    print(f"  {name}: mean MSE {np.mean(mse):.4f}  mean Pearson {np.mean(r):.4f}  "
          f"({time.time()-t0:.0f}s)")
d = np.abs(out["fp32"]["pred"] - out["int8"]["pred"])
print(f"  |fp32 - int8| per prediction: mean {d.mean():.4f}  max {d.max():.4f}")
print(f"  delta mean Pearson: {np.mean(out['int8']['pearson'])-np.mean(out['fp32']['pearson']):+.4f}")

json.dump({"rows": [{"config": c, "mean_ms": m, "p90_ms": p} for c, m, p in rows],
           "int8_accuracy": {k: {"mse": v["mse"], "pearson": v["pearson"]}
                             for k, v in out.items()}},
          open(os.path.join(RUN, "cpu_optim.json"), "w"), indent=2)
print(f"\nwrote {RUN}/cpu_optim.json")
