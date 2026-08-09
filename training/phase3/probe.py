#!/usr/bin/env python3
"""Measure real training throughput for the CURRENT config and project the run.

Runs genuine forward+backward steps on a random, augmentation-mixed sample so
the number reflects this box, this max_len, and this optimizer -- not an
extrapolation from a forward-only benchmark.
"""
import json, os, random, sys, time
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import numpy as np, torch, pyarrow.parquet as pq
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from augment import augment
from model import ResumeJDScorer, param_groups

HERE = os.path.dirname(os.path.abspath(__file__))
cfg = json.load(open(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "config.json")))
A, ML = cfg["aspects"], cfg["max_len"]
N_SAMPLE, N_STEPS, WARM = 1600, 40, 8

tok = AutoTokenizer.from_pretrained(cfg["encoder"])
pf = pq.ParquetFile(os.path.join(cfg["data_dir"], "train.parquet"))
n_train = pf.metadata.num_rows

# random row groups so the sample is not the first-N resumes
rg = list(range(pf.num_row_groups))
random.Random(0).shuffle(rg)
res, jds = [], []
for i in rg:
    t = pf.read_row_group(i, columns=["resume_text", "jd_text"])
    res += t.column("resume_text").to_pylist()
    jds += t.column("jd_text").to_pylist()
    if len(res) >= N_SAMPLE * 3:
        break
idx = random.Random(1).sample(range(len(res)), min(N_SAMPLE, len(res)))
res, jds = [res[i] for i in idx], [jds[i] for i in idx]

# train_aug is a 50/50 mix of original and augmented rows
rng = random.Random(42)
half = len(res) // 2
res = res[:half] + [augment(x, rng) for x in res[half:]]
jds = jds[:half] + [augment(x, rng) for x in jds[half:]]

lens = [len(a) + len(b) + 3 for a, b in
        zip(tok(res, add_special_tokens=False)["input_ids"],
            tok(jds, add_special_tokens=False)["input_ids"])]
lens = np.array(lens)
print(f"sample n={len(lens):,}  (50% augmented)")
print(f"n_tok_pair  p50={np.percentile(lens,50):.0f} p90={np.percentile(lens,90):.0f} "
      f"p99={np.percentile(lens,99):.0f} max={lens.max()}")
print(f"truncated at max_len={ML}: {100*(lens>ML).mean():.2f}% of pairs")
print(f"mean admitted tokens: {np.minimum(lens, ML).mean():.0f}\n")

model = ResumeJDScorer(cfg["encoder"], tok.cls_token_id, tok.sep_token_id, tok.pad_token_id,
                       np.array([2.0, 3.0, 2.3, 1.9]), a_dim=cfg["a_dim"], hidden=cfg["hidden"],
                       dropout=cfg["dropout"], n_train_layers=cfg["n_train_layers"],
                       use_rel_logit=cfg["use_rel_logit"]).cuda()
if cfg.get("gradient_checkpointing"):
    model.backbone.gradient_checkpointing_enable()
model.train()
opt = torch.optim.AdamW(param_groups(model, cfg["lr_encoder"], cfg["lr_new"], cfg["weight_decay"]))

# length-bucketed batches, exactly as the trainer builds them
order = np.argsort(lens, kind="stable")
B = cfg["batch_size"]
batches = [order[i:i + B] for i in range(0, len(order), B)]
random.Random(2).shuffle(batches)

peak, t0, n_seen = 0.0, None, 0
for s in range(N_STEPS):
    b = batches[s % len(batches)]
    enc = tok([res[i] for i in b], [jds[i] for i in b], truncation="longest_first",
              max_length=ML, padding=True, return_tensors="pt")
    ids, am = enc["input_ids"].cuda(), enc["attention_mask"].cuda()
    y = torch.full((len(b), 4), 3.0, device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        yh = model(ids, am)
    loss = ((yh.float() - y) ** 2).mean()
    (loss / cfg["grad_accum"]).backward()
    if (s + 1) % cfg["grad_accum"] == 0:
        torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], 1.0)
        opt.step(); opt.zero_grad(set_to_none=True)
    if s == WARM:                      # start timing after warmup
        torch.cuda.synchronize(); t0 = time.time(); n_seen = 0
    elif s > WARM:
        n_seen += len(b)
    peak = max(peak, torch.cuda.max_memory_allocated() / 1e9)
torch.cuda.synchronize()
sps = n_seen / (time.time() - t0)

print(f"measured: {sps:.1f} seq/s  (fwd+bwd, batch {B}, peak {peak:.2f} GB)\n")

n_aug = n_train * 2
micro = n_aug / B
steps = micro / cfg["grad_accum"]
train_h = n_aug * cfg["epochs"] / sps / 3600
ev_rows = 2 * min(cfg["eval_subset"] or 10**9, 87028)
n_ev = int(steps * cfg["epochs"] // cfg["eval_every"]) + cfg["epochs"]
eval_h = n_ev * ev_rows / (sps * 1.6) / 3600      # eval has no backward
final_h = 2 * 87028 / (sps * 1.6) / 3600          # full val+test at the end

print(f"train_aug rows        {n_aug:,}")
print(f"optimizer steps       {int(steps*cfg['epochs']):,}  ({cfg['epochs']} epochs)")
print(f"evals during training {n_ev}  (every {cfg['eval_every']} steps, {ev_rows:,} rows each)")
print(f"\n  training   {train_h:6.1f} h")
print(f"  evals      {eval_h:6.1f} h")
print(f"  final full {final_h:6.1f} h")
print(f"  TOTAL      {train_h+eval_h+final_h:6.1f} h")
