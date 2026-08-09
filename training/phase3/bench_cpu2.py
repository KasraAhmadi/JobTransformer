#!/usr/bin/env python3
"""Blanket int8 dynamic quantization wrecks this model (Pearson 0.75 -> 0.33).

Hypothesis: the damage is in the attention Pooler (its Linear feeds a softmax,
so quantization error is amplified) and the 3073-dim heads -- not in the encoder
GEMMs, which is where the time actually goes. Test selective quantization.
"""
import json, os, sys, time
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import numpy as np, torch, torch.nn as nn, pyarrow.parquet as pq
from transformers import AutoTokenizer
from scipy.stats import pearsonr
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import PairTable, Collator, BucketSampler
from model import ResumeJDScorer

HERE = os.path.dirname(os.path.abspath(__file__))
RUN = os.path.join(HERE, "runs/phase3_seed42")
ck = torch.load(os.path.join(RUN, "best.pt"), weights_only=False, map_location="cpu")
cfg = ck["config"]; A = cfg["aspects"]
tok = AutoTokenizer.from_pretrained(cfg["encoder"])
torch.set_num_threads(2)
ML = 1024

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


def quantize_encoder_only(m, per_channel=False):
    """Quantize the encoder's transformer Linears in place; leave the pooling
    scorer, the reranker head and the 4 regression heads in fp32."""
    qc = (torch.ao.quantization.per_channel_dynamic_qconfig if per_channel
          else torch.ao.quantization.default_dynamic_qconfig)
    for layer in m.backbone.layers:
        torch.ao.quantization.quantize_dynamic(
            layer, {nn.Linear: qc}, dtype=torch.qint8, inplace=True)
    return m


def latency(m, iters=10):
    ts = []
    for i in range(iters + 2):
        t0 = time.perf_counter()
        enc = tok([res[i % len(res)]], [jds[i % len(jds)]], truncation="longest_first",
                  max_length=ML, padding=True, return_tensors="pt")
        with torch.inference_mode():
            m(enc["input_ids"], enc["attention_mask"])
        if i >= 2:
            ts.append((time.perf_counter() - t0) * 1e3)
    return float(np.mean(ts)), float(np.percentile(ts, 90))


ds = PairTable(os.path.join(cfg["data_dir"], "test.parquet"), A, cfg["missing_policy"])
strict = ds.t.column("strict_eval").to_numpy(zero_copy_only=False).astype(bool)
ds = ds.subset(np.where(strict)[0][:192])


def accuracy(m):
    ld = DataLoader(ds, batch_sampler=BucketSampler(ds.approx, 8, False, 42),
                    collate_fn=Collator(tok, ML), num_workers=2)
    P, Y = [], []
    with torch.inference_mode():
        for ids, am, y in ld:
            P.append(m(ids, am).float().clamp(1, 5).numpy()); Y.append(y.numpy())
    P, Y = np.concatenate(P), np.concatenate(Y)
    mse, r = [], []
    for i in range(4):
        k = np.isfinite(Y[:, i])
        mse.append(float(((P[k, i] - Y[k, i]) ** 2).mean()))
        r.append(float(pearsonr(P[k, i], Y[k, i])[0]))
    return float(np.mean(mse)), float(np.mean(r)), P


variants = {
    "fp32 (reference)": build(),
    "int8 encoder only, per-tensor": quantize_encoder_only(build(), per_channel=False),
    "int8 encoder only, per-channel": quantize_encoder_only(build(), per_channel=True),
    "int8 everything (from bench_cpu)": torch.ao.quantization.quantize_dynamic(
        build(), {nn.Linear}, dtype=torch.qint8),
}

print(f"max_len={ML}, 2 threads, {len(ds)} strict test pairs\n")
print(f"{'variant':<36s}{'mean ms':>9s}{'p90':>8s}{'speedup':>9s}{'MSE':>9s}{'Pearson':>9s}{'dr':>8s}")
print("-" * 88)
ref_ms = ref_r = None
out = {}
for name, m in variants.items():
    ms, p90 = latency(m)
    mse, r, _ = accuracy(m)
    if ref_ms is None:
        ref_ms, ref_r = ms, r
    print(f"{name:<36s}{ms:>9.0f}{p90:>8.0f}{ref_ms/ms:>8.2f}x{mse:>9.4f}{r:>9.4f}{r-ref_r:>+8.4f}")
    out[name] = {"mean_ms": ms, "p90_ms": p90, "mse": mse, "pearson": r}

json.dump(out, open(os.path.join(RUN, "cpu_optim2.json"), "w"), indent=2)
print(f"\nwrote {RUN}/cpu_optim2.json")
