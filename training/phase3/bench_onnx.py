#!/usr/bin/env python3
"""ONNX Runtime on CPU: graph fusion without touching numerics.

Unlike int8, this should not move the predictions at all -- so accuracy is
verified as an equivalence check against the PyTorch reference.
"""
import json, os, sys, time
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import numpy as np, torch, pyarrow.parquet as pq
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import ResumeJDScorer

HERE = os.path.dirname(os.path.abspath(__file__))
RUN = os.path.join(HERE, "runs/phase3_seed42")
ONNX = os.path.join(RUN, "model.onnx")
ck = torch.load(os.path.join(RUN, "best.pt"), weights_only=False, map_location="cpu")
cfg = ck["config"]
tok = AutoTokenizer.from_pretrained(cfg["encoder"])
torch.set_num_threads(2)
ML = 1024

m = ResumeJDScorer(cfg["encoder"], tok.cls_token_id, tok.sep_token_id, tok.pad_token_id,
                   np.array(ck["label_mean"]), a_dim=cfg["a_dim"], hidden=cfg["hidden"],
                   dropout=cfg["dropout"], n_train_layers=cfg["n_train_layers"],
                   use_rel_logit=cfg["use_rel_logit"])
m.load_state_dict(ck["model"]); m.eval()

t = pq.ParquetFile(os.path.join(cfg["data_dir"], "val.parquet")).read_row_group(
    0, columns=["resume_text", "jd_text"])
res = t.column("resume_text").to_pylist()[:48]
jds = t.column("jd_text").to_pylist()[:48]

if not os.path.exists(ONNX):
    print("exporting to ONNX (dynamic sequence length)...", flush=True)
    enc = tok([res[0]], [jds[0]], truncation="longest_first", max_length=ML,
              padding=True, return_tensors="pt")
    try:
        torch.onnx.export(
            m, (enc["input_ids"], enc["attention_mask"]), ONNX,
            input_names=["input_ids", "attention_mask"], output_names=["scores"],
            dynamic_axes={"input_ids": {0: "batch", 1: "seq"},
                          "attention_mask": {0: "batch", 1: "seq"},
                          "scores": {0: "batch"}},
            opset_version=17, do_constant_folding=True)
        print(f"exported -> {os.path.getsize(ONNX)/1e6:.0f} MB")
    except Exception as e:
        print(f"EXPORT FAILED: {type(e).__name__}: {str(e)[:400]}")
        sys.exit(1)

import onnxruntime as ort
so = ort.SessionOptions()
so.intra_op_num_threads = 2
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
sess = ort.InferenceSession(ONNX, so, providers=["CPUExecutionProvider"])


def bench(fn, iters=10):
    ts = []
    for i in range(iters + 2):
        t0 = time.perf_counter()
        fn(i)
        if i >= 2:
            ts.append((time.perf_counter() - t0) * 1e3)
    return float(np.mean(ts)), float(np.percentile(ts, 90))


def enc_of(i):
    return tok([res[i % len(res)]], [jds[i % len(jds)]], truncation="longest_first",
               max_length=ML, padding=True, return_tensors="pt")


def torch_fn(i):
    e = enc_of(i)
    with torch.inference_mode():
        return m(e["input_ids"], e["attention_mask"])


def onnx_fn(i):
    e = enc_of(i)
    return sess.run(None, {"input_ids": e["input_ids"].numpy(),
                           "attention_mask": e["attention_mask"].numpy()})[0]


tm, tp = bench(torch_fn)
om, op = bench(onnx_fn)
print(f"\n{'runtime':<28s}{'mean ms':>10s}{'p90 ms':>10s}{'speedup':>10s}")
print("-" * 58)
print(f"{'PyTorch eager fp32':<28s}{tm:>10.0f}{tp:>10.0f}{1.0:>9.2f}x")
print(f"{'ONNX Runtime fp32':<28s}{om:>10.0f}{op:>10.0f}{tm/om:>9.2f}x")

# equivalence: graph fusion must not change the numbers
d = []
for i in range(12):
    a = torch_fn(i).float().numpy()
    b = onnx_fn(i)
    d.append(np.abs(a - b).max())
print(f"\nmax |pytorch - onnx| over 12 pairs: {max(d):.2e}  "
      f"({'equivalent' if max(d) < 1e-3 else 'DIVERGENT -- do not use'})")

json.dump({"torch_ms": tm, "torch_p90": tp, "onnx_ms": om, "onnx_p90": op,
           "speedup": tm / om, "max_abs_diff": float(max(d))},
          open(os.path.join(RUN, "onnx_bench.json"), "w"), indent=2)
print(f"\nwrote {RUN}/onnx_bench.json")
