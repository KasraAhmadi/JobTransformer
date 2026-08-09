#!/usr/bin/env python3
"""Inference latency for the trained checkpoint, CPU and GPU, at MAX_LEN=1500.

Eager PyTorch, no ONNX / quantization / compile -- the honest pre-optimization
baseline. Measures tokenize + forward separately so you can see which dominates.
"""
import argparse, json, os, sys, time
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import numpy as np, torch, pyarrow.parquet as pq
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import ResumeJDScorer

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--run", default=os.path.join(HERE, "runs/phase3_seed42"))
ap.add_argument("--max-len", type=int, default=1500)
ap.add_argument("--iters", type=int, default=30)
ap.add_argument("--cpu-iters", type=int, default=8)
args = ap.parse_args()

ck = torch.load(os.path.join(args.run, "best.pt"), weights_only=False, map_location="cpu")
cfg = ck["config"]
ML = args.max_len
print(f"checkpoint step {ck['step']:,} | trained at max_len={cfg['max_len']}, "
      f"benchmarking at {ML}")
print(f"torch {torch.__version__} | threads {torch.get_num_threads()} | "
      f"gpu {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}\n")

tok = AutoTokenizer.from_pretrained(cfg["encoder"])

# real pairs, so lengths are realistic rather than synthetic
t = pq.ParquetFile(os.path.join(cfg["data_dir"], "val.parquet")).read_row_group(
    0, columns=["resume_text", "jd_text"])
res = t.column("resume_text").to_pylist()[:512]
jds = t.column("jd_text").to_pylist()[:512]

lens = np.array([len(a) + len(b) + 3 for a, b in
                 zip(tok(res, add_special_tokens=False)["input_ids"],
                     tok(jds, add_special_tokens=False)["input_ids"])])
print(f"sample n={len(lens)}  n_tok_pair p50={np.percentile(lens,50):.0f} "
      f"p90={np.percentile(lens,90):.0f} max={lens.max()}")
print(f"truncated at max_len={ML}: {100*(lens>ML).mean():.1f}% of pairs\n")


def build(device, dtype):
    m = ResumeJDScorer(cfg["encoder"], tok.cls_token_id, tok.sep_token_id, tok.pad_token_id,
                       np.array(ck["label_mean"]), a_dim=cfg["a_dim"], hidden=cfg["hidden"],
                       dropout=cfg["dropout"], n_train_layers=cfg["n_train_layers"],
                       use_rel_logit=cfg["use_rel_logit"])
    m.load_state_dict(ck["model"])
    return m.to(device=device, dtype=dtype).eval()


def bench(m, device, bs, iters, autocast_dtype=None, pad_to_max=True):
    """Returns (tokenize_ms, forward_ms, total_ms) per BATCH, plus percentiles."""
    tk, fw = [], []
    n = len(res)
    for i in range(iters + 3):
        sl = slice((i * bs) % (n - bs), (i * bs) % (n - bs) + bs)
        t0 = time.perf_counter()
        enc = tok(res[sl], jds[sl], truncation="longest_first", max_length=ML,
                  padding="max_length" if pad_to_max else True, return_tensors="pt")
        ids = enc["input_ids"].to(device); am = enc["attention_mask"].to(device)
        if device == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        with torch.no_grad():
            if autocast_dtype is not None:
                with torch.autocast(device, dtype=autocast_dtype):
                    m(ids, am)
            else:
                m(ids, am)
        if device == "cuda":
            torch.cuda.synchronize()
        t2 = time.perf_counter()
        if i >= 3:                       # discard warmup
            tk.append((t1 - t0) * 1e3); fw.append((t2 - t1) * 1e3)
    tk, fw = np.array(tk), np.array(fw)
    tot = tk + fw
    return tk.mean(), fw.mean(), tot.mean(), np.percentile(tot, 50), np.percentile(tot, 90)


rows = []
# ---------------- GPU ----------------
if torch.cuda.is_available():
    m = build("cuda", torch.bfloat16)
    print("=" * 92)
    print(f"GPU  {torch.cuda.get_device_name(0)}  bf16, padded to {ML}")
    print(f"{'batch':>6s}{'tokenize':>11s}{'forward':>11s}{'total/batch':>14s}"
          f"{'per pair':>11s}{'p90/batch':>12s}{'pairs/s':>10s}{'peak GB':>9s}")
    for bs in (1, 4, 8, 16, 32):
        try:
            torch.cuda.reset_peak_memory_stats()
            tk, fw, tot, p50, p90 = bench(m, "cuda", bs, args.iters, torch.bfloat16)
            pk = torch.cuda.max_memory_allocated() / 1e9
            print(f"{bs:>6d}{tk:>10.1f}m{fw:>10.1f}m{tot:>13.1f}m{tot/bs:>10.1f}m"
                  f"{p90:>11.1f}m{1000*bs/tot:>10.1f}{pk:>9.2f}")
            rows.append({"device": "gpu", "batch": bs, "tokenize_ms": tk, "forward_ms": fw,
                         "total_ms": tot, "per_pair_ms": tot / bs, "pairs_per_s": 1000 * bs / tot,
                         "peak_gb": pk})
        except torch.cuda.OutOfMemoryError:
            print(f"{bs:>6d}  OOM"); torch.cuda.empty_cache()
    del m; torch.cuda.empty_cache()

# ---------------- CPU ----------------
print("\n" + "=" * 92)
nthread = torch.get_num_threads()
m = build("cpu", torch.float32)
print(f"CPU  {nthread} threads, fp32, padded to {ML}")
print(f"{'batch':>6s}{'tokenize':>11s}{'forward':>11s}{'total/batch':>14s}"
      f"{'per pair':>11s}{'p90/batch':>12s}{'pairs/s':>10s}")
for bs in (1, 4, 8):
    tk, fw, tot, p50, p90 = bench(m, "cpu", bs, args.cpu_iters)
    print(f"{bs:>6d}{tk:>10.1f}m{fw:>10.1f}m{tot:>13.1f}m{tot/bs:>10.1f}m"
          f"{p90:>11.1f}m{1000*bs/tot:>10.2f}")
    rows.append({"device": "cpu", "batch": bs, "tokenize_ms": tk, "forward_ms": fw,
                 "total_ms": tot, "per_pair_ms": tot / bs, "pairs_per_s": 1000 * bs / tot})

# single pair, dynamic padding -- the realistic online-serving case
print("\n" + "=" * 92)
print("Single pair, dynamic padding (real request length, not padded to max_len):")
for dev, dt, ac, it in (("cuda", torch.bfloat16, torch.bfloat16, args.iters),
                        ("cpu", torch.float32, None, args.cpu_iters)):
    if dev == "cuda" and not torch.cuda.is_available():
        continue
    mm = build(dev, dt)
    tk, fw, tot, p50, p90 = bench(mm, dev, 1, it, ac, pad_to_max=False)
    print(f"  {dev:4s}  tokenize {tk:6.1f} ms + forward {fw:8.1f} ms = "
          f"{tot:8.1f} ms   (p90 {p90:8.1f} ms)")
    rows.append({"device": dev + "_dynamic_bs1", "batch": 1, "tokenize_ms": tk,
                 "forward_ms": fw, "total_ms": tot, "per_pair_ms": tot})
    del mm
    if dev == "cuda":
        torch.cuda.empty_cache()

json.dump({"max_len": ML, "torch": torch.__version__, "threads": nthread,
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
           "truncated_pct": float(100 * (lens > ML).mean()), "rows": rows},
          open(os.path.join(args.run, "latency.json"), "w"), indent=2)
print(f"\nwrote {args.run}/latency.json")
