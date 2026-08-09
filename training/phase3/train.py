#!/usr/bin/env python3
"""Phase 3 -- train the model. One run, three logged series, per-aspect MSE."""
import argparse, json, math, os, sys, time
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import PairTable, Collator, BucketSampler, subset_indices
from model import ResumeJDScorer, param_groups

HERE = os.path.dirname(os.path.abspath(__file__))


def verify_template(tok):
    """Sec 3. The seg = cumsum(sep) - sep derivation depends on this exactly."""
    ids = tok("AAA", "BBB")["input_ids"]
    dec = tok.decode(ids)
    ok = (ids[0] == tok.cls_token_id and ids[-1] == tok.sep_token_id
          and ids.count(tok.sep_token_id) == 2)
    print(f"[template] {dec!r}  ids={ids}")
    print(f"[template] [CLS] A [SEP] B [SEP]: {'OK' if ok else 'MISMATCH'}")
    if not ok:
        raise RuntimeError("pair template is not [CLS] A [SEP] B [SEP]; build ids manually")
    if "token_type_ids" in tok("AAA", "BBB"):
        raise RuntimeError("tokenizer returned token_type_ids; ModernBERT has none")
    return ok


@torch.no_grad()
def evaluate(model, loader, device, n_aspects, clamp=True):
    model.eval()
    se = torch.zeros(n_aspects, dtype=torch.float64)
    ae = torch.zeros(n_aspects, dtype=torch.float64)
    cnt = torch.zeros(n_aspects, dtype=torch.float64)
    for ids, am, y in loader:
        ids, am, y = ids.to(device, non_blocking=True), am.to(device, non_blocking=True), y.to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            yh = model(ids, am)
        yh = yh.float()
        if clamp:
            yh = yh.clamp(1, 5)
        m = torch.isfinite(y)
        d = (yh - torch.nan_to_num(y)) * m
        se += (d ** 2).sum(0).double().cpu()
        ae += d.abs().sum(0).double().cpu()
        cnt += m.sum(0).double().cpu()
    mse = (se / cnt.clamp(min=1)).numpy()
    mae = (ae / cnt.clamp(min=1)).numpy()
    return {"mse": float(mse.mean()), "mse_per_aspect": mse.tolist(),
            "mae_per_aspect": mae.tolist(), "n": cnt.tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(HERE, "config.json"))
    ap.add_argument("--smoke", action="store_true",
                    help="tiny end-to-end run: a few hundred rows, ~40 steps")
    args = ap.parse_args()
    cfg = json.load(open(args.config))
    A = cfg["aspects"]
    device = "cuda"
    torch.manual_seed(cfg["seed"]); np.random.seed(cfg["seed"])

    run = cfg["run_name"] + ("_smoke" if args.smoke else "")
    rd = os.path.join(cfg["out_dir"], run)
    os.makedirs(rd, exist_ok=True)
    json.dump(cfg, open(os.path.join(rd, "config_used.json"), "w"), indent=2)

    tok = AutoTokenizer.from_pretrained(cfg["encoder"])
    verify_template(tok)

    d = cfg["data_dir"]
    train_path = os.path.join(d, cfg["train_file"])
    if not os.path.exists(train_path):
        raise SystemExit(f"missing {train_path}\nRun augment.py first.")
    print("\n[data] loading...", flush=True)
    tr = PairTable(train_path, A, cfg["missing_policy"])
    va = PairTable(os.path.join(d, "val.parquet"), A, cfg["missing_policy"])
    te = PairTable(os.path.join(d, "test.parquet"), A, cfg["missing_policy"])
    print(f"[data] train {len(tr):,} | val {len(va):,} | test {len(te):,}")

    # ---- sec 4.1 imputation gate ------------------------------------------
    print("\n[imputation] missing values in train, imputed to 3.0:")
    worst = 0.0
    for i, a in enumerate(A):
        pct = 100 * tr.missing_counts[i] / len(tr)
        worst = max(worst, pct)
        flag = "   <-- EXCEEDS THE 5% BAR" if pct > 5 else ""
        print(f"  {a:24s} {tr.missing_counts[i]:>9,}  ({pct:5.2f}%){flag}")
    if worst > 5 and cfg["missing_policy"] == "impute_3.0" and not cfg.get("ack_high_imputation"):
        raise SystemExit(
            f"\nSTOP (spec 4.1): {worst:.1f}% of one aspect is imputed to 3.0, above the ~5% bar.\n"
            "At this volume that head is taught to predict the midpoint for a large slice of\n"
            "the data, which drags it toward the mean: expect a deceptively low MSE next to a\n"
            "low correlation. seniority_fit is also missing NON-randomly (68.8% missing in the\n"
            "hard_low band vs 5.5% in high), so the imputed rows are concentrated in poor matches.\n\n"
            "Choose one, then rerun:\n"
            "  1. set ack_high_imputation=true   -- proceed as specified, eyes open\n"
            "  2. set missing_policy='mask'      -- drop missing entries from the loss instead\n")

    label_mean = np.nanmean(np.where(tr.missing, np.nan, tr.y), axis=0)
    print(f"\n[targets] train mean per aspect (head bias init): "
          f"{[round(float(x),3) for x in label_mean]}")

    if args.smoke:
        tr = tr.subset(np.arange(min(cfg.get("smoke_rows", 3200), len(tr))))
        va = va.subset(np.arange(min(512, len(va))))
        te = te.subset(np.arange(min(512, len(te))))
        cfg = dict(cfg, epochs=1, eval_every=25, eval_subset=256, log_every=5)
        print(f"[smoke] train {len(tr):,} | val {len(va):,} | test {len(te):,}")

    # ---- model -------------------------------------------------------------
    model = ResumeJDScorer(
        cfg["encoder"], tok.cls_token_id, tok.sep_token_id, tok.pad_token_id,
        label_mean, n_aspects=len(A), a_dim=cfg["a_dim"], hidden=cfg["hidden"],
        dropout=cfg["dropout"], n_train_layers=cfg["n_train_layers"],
        use_rel_logit=cfg["use_rel_logit"]).to(device)
    if cfg.get("gradient_checkpointing"):
        model.backbone.gradient_checkpointing_enable()

    print(f"\n[model] classifier_pooling={model.pooling} "
          f"(rel_logit uses {'CLS' if model.pooling=='cls' else 'masked mean'})")
    tp = sum(p.numel() for p in model.parameters() if p.requires_grad)
    tot = sum(p.numel() for p in model.parameters())
    print(f"[model] trainable {tp/1e6:.2f} M / {tot/1e6:.2f} M total")
    if not (12e6 < tp < 22e6):
        raise RuntimeError(f"trainable={tp/1e6:.1f}M, expected ~16.5M -- freeze went wrong (spec 1.6)")

    groups = param_groups(model, cfg["lr_encoder"], cfg["lr_new"], cfg["weight_decay"])
    print(f"[opt] group sizes: encoder_decay={len(groups[0]['params'])} "
          f"encoder_nodecay={len(groups[1]['params'])} new={len(groups[2]['params'])}")
    print(f"[opt] lrs: {[g['lr'] for g in groups]}")
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.999), eps=1e-8)

    coll = Collator(tok, cfg["max_len"])
    sampler = BucketSampler(tr.approx, cfg["batch_size"], True, cfg["seed"])
    train_loader = DataLoader(tr, batch_sampler=sampler, collate_fn=coll,
                              num_workers=cfg["num_workers"], pin_memory=True)

    def eval_loader(ds, k):
        sub = ds.subset(subset_indices(len(ds), k, cfg["seed"]))
        s = BucketSampler(sub.approx, cfg["batch_size"] * 2, False, cfg["seed"])
        return DataLoader(sub, batch_sampler=s, collate_fn=coll,
                          num_workers=cfg["num_workers"], pin_memory=True)

    va_loader = eval_loader(va, cfg["eval_subset"])
    te_loader = eval_loader(te, cfg["eval_subset"])

    accum = cfg["grad_accum"]
    steps_per_epoch = max(1, len(sampler) // accum)
    total_steps = steps_per_epoch * cfg["epochs"]
    warm = max(1, int(cfg["warmup_frac"] * total_steps))

    def lr_scale(s):
        if s < warm:
            return s / warm
        p = (s - warm) / max(1, total_steps - warm)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, p)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_scale)
    print(f"\n[plan] {len(sampler):,} micro-batches/epoch, {steps_per_epoch:,} optimizer "
          f"steps/epoch, {total_steps:,} total, warmup {warm:,}")
    print(f"[plan] eval every {cfg['eval_every']} steps on "
          f"{min(cfg['eval_subset'] or len(va), len(va)):,} val / "
          f"{min(cfg['eval_subset'] or len(te), len(te)):,} test rows\n", flush=True)

    # log is append-only per spec, so a rerun into the same directory would
    # overlay two runs on one plot. Every record carries a run_id and plot.py
    # renders only the newest, which keeps the history without corrupting curves.
    run_id = time.strftime("%Y%m%dT%H%M%S")
    logf = open(os.path.join(rd, "log.jsonl"), "a")
    print(f"[log] run_id={run_id} -> {rd}/log.jsonl")

    def emit(o):
        logf.write(json.dumps({"run_id": run_id, **o}) + "\n"); logf.flush()

    best, best_step = float("inf"), -1
    ema, step, micro, t0 = None, 0, 0, time.time()

    def do_eval(step, epoch):
        nonlocal best, best_step
        v = evaluate(model, va_loader, device, len(A))
        t = evaluate(model, te_loader, device, len(A))
        for name, r in (("val", v), ("test", t)):
            emit({"step": step, "epoch": round(epoch, 4), "split": name,
                  "mse": r["mse"], "mse_per_aspect": r["mse_per_aspect"],
                  "mae_per_aspect": r["mae_per_aspect"],
                  "lr": sched.get_last_lr()[-1], "wall_s": round(time.time() - t0, 1)})
        print(f"[step {step:>6,}] val {v['mse']:.4f} | test {t['mse']:.4f} | "
              f"{(time.time()-t0)/60:.1f} min", flush=True)
        # selection on validation only; the test series is written, never read here
        if v["mse"] < best:
            best, best_step = v["mse"], step
            torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(),
                        "step": step, "config": cfg, "val_mse": v["mse"],
                        "label_mean": label_mean.tolist()},
                       os.path.join(rd, "best.pt"))
        model.train()

    model.train()
    for ep in range(cfg["epochs"]):
        sampler.set_epoch(ep)
        for ids, am, y in train_loader:
            ids, am, y = ids.to(device, non_blocking=True), am.to(device, non_blocking=True), y.to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                yh = model(ids, am)
            yh = yh.float()
            # no clamping in the loss: it would zero the gradient exactly when
            # the prediction is out of range, which is when it is most needed
            m = torch.isfinite(y)
            loss = (((yh - torch.nan_to_num(y)) ** 2) * m).sum() / m.sum().clamp(min=1)
            (loss / accum).backward()
            micro += 1

            if micro % accum == 0:
                torch.nn.utils.clip_grad_norm_(
                    [p for g in opt.param_groups for p in g["params"]], cfg["grad_clip"])
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                step += 1
                l = loss.item()
                ema = l if ema is None else cfg["ema_decay"] * ema + (1 - cfg["ema_decay"]) * l
                if step % cfg["log_every"] == 0:
                    emit({"step": step, "epoch": round(ep + micro / max(1, len(sampler)), 4),
                          "split": "train", "mse": ema, "lr": sched.get_last_lr()[-1],
                          "wall_s": round(time.time() - t0, 1)})
                if step % cfg["eval_every"] == 0:
                    do_eval(step, ep + micro / max(1, len(sampler)))
        do_eval(step, ep + 1.0)

    print(f"\n[done] best val MSE {best:.4f} @ step {best_step:,} "
          f"({(time.time()-t0)/3600:.2f} h)", flush=True)

    # ---- sec 7 final table, FULL val/test at the selected checkpoint --------
    ck = torch.load(os.path.join(rd, "best.pt"), weights_only=False)
    model.load_state_dict(ck["model"])
    full = {}
    for name, ds in (("train", tr), ("validation", va), ("test", te)):
        # train is subsampled for cost; val/test are evaluated in FULL here
        k = cfg["eval_subset"] if name == "train" else 0
        full[name] = evaluate(model, eval_loader(ds, k), device, len(A))

    # baseline = MSE of always predicting the train mean, on observed labels only
    var = np.nanvar(np.where(tr.missing, np.nan, tr.y), axis=0)
    results = {"best_step": best_step, "best_val_mse": best,
               "trainable_params": int(tp), "config": cfg,
               "baseline_mse_train_variance": var.tolist(), **full}
    json.dump(results, open(os.path.join(rd, "results.json"), "w"), indent=2)

    w = 22
    print("\n" + "=" * 100)
    print(f"{'MSE (clamped to [1,5])':<14s}" + "".join(f"{a[:20]:>{w}s}" for a in A) + f"{'mean':>10s}")
    print("-" * 100)
    for name in ("train", "validation", "test"):
        r = full[name]
        print(f"{name:<14s}" + "".join(f"{x:>{w}.4f}" for x in r["mse_per_aspect"])
              + f"{np.mean(r['mse_per_aspect']):>10.4f}")
    print(f"{'baseline*':<14s}" + "".join(f"{x:>{w}.4f}" for x in var) + f"{np.mean(var):>10.4f}")
    print("-" * 100)
    for name in ("train", "validation", "test"):
        r = full[name]
        print(f"MAE {name:<10s}" + "".join(f"{x:>{w}.4f}" for x in r["mae_per_aspect"])
              + f"{np.mean(r['mae_per_aspect']):>10.4f}")
    print("=" * 100)
    print("* baseline = variance of the train labels, i.e. the MSE of always predicting")
    print("  the train mean. An aspect that does not clearly beat this has learned nothing.")
    print(f"\nwrote {rd}/results.json")


if __name__ == "__main__":
    main()
