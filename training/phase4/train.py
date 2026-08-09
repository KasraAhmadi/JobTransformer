#!/usr/bin/env python3
"""Phase 4 -- retrain with the repaired pooler, entmax attention and an entropy
penalty. Same data, splits and metrics as Phase 3 so the numbers are comparable.
"""
import argparse, json, math, os, sys, time
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np, torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import PairTable, Collator, BucketSampler, subset_indices
from model import ResumeJDScorer, param_groups, attention_entropy

HERE = os.path.dirname(os.path.abspath(__file__))


@torch.no_grad()
def evaluate(model, loader, device, n_aspects):
    model.eval()
    se = torch.zeros(n_aspects, dtype=torch.float64)
    ae = torch.zeros(n_aspects, dtype=torch.float64)
    cnt = torch.zeros(n_aspects, dtype=torch.float64)
    er, ej, nb = 0.0, 0.0, 0
    for ids, am, y in loader:
        ids, am, y = ids.to(device, non_blocking=True), am.to(device, non_blocking=True), y.to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            yh, aR, aJ, mR, mJ = model(ids, am, return_attn=True)
        yh = yh.float().clamp(1, 5)
        m = torch.isfinite(y)
        d = (yh - torch.nan_to_num(y)) * m
        se += (d ** 2).sum(0).double().cpu()
        ae += d.abs().sum(0).double().cpu()
        cnt += m.sum(0).double().cpu()
        er += attention_entropy(aR.float(), mR).item()
        ej += attention_entropy(aJ.float(), mJ).item()
        nb += 1
    mse = (se / cnt.clamp(min=1)).numpy()
    return {"mse": float(mse.mean()), "mse_per_aspect": mse.tolist(),
            "mae_per_aspect": (ae / cnt.clamp(min=1)).numpy().tolist(),
            "ent_r": er / max(nb, 1), "ent_j": ej / max(nb, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(HERE, "config.json"))
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    cfg = json.load(open(args.config))
    A = cfg["aspects"]; device = "cuda"
    torch.manual_seed(cfg["seed"]); np.random.seed(cfg["seed"])

    run = cfg["run_name"] + ("_smoke" if args.smoke else "")
    rd = os.path.join(cfg["out_dir"], run)
    os.makedirs(rd, exist_ok=True)
    json.dump(cfg, open(os.path.join(rd, "config_used.json"), "w"), indent=2)

    tok = AutoTokenizer.from_pretrained(cfg["encoder"])
    ids_ = tok("AAA", "BBB")["input_ids"]
    assert ids_.count(tok.sep_token_id) == 2 and ids_[0] == tok.cls_token_id, "pair template"
    print(f"[template] {tok.decode(ids_)!r} OK")

    d = cfg["data_dir"]
    tr = PairTable(os.path.join(d, cfg["train_file"]), A, cfg["missing_policy"])
    va = PairTable(os.path.join(d, "val.parquet"), A, cfg["missing_policy"])
    te = PairTable(os.path.join(d, "test.parquet"), A, cfg["missing_policy"])
    print(f"[data] train {len(tr):,} | val {len(va):,} | test {len(te):,}")
    label_mean = np.nanmean(np.where(tr.missing, np.nan, tr.y), axis=0)
    print(f"[targets] head bias init {[round(float(x),3) for x in label_mean]}")

    if args.smoke:
        tr = tr.subset(np.arange(min(3200, len(tr))))
        va = va.subset(np.arange(min(512, len(va))))
        te = te.subset(np.arange(min(512, len(te))))
        cfg = dict(cfg, epochs=1, eval_every=25, eval_subset=256, log_every=5)

    model = ResumeJDScorer(
        cfg["encoder"], tok.cls_token_id, tok.sep_token_id, tok.pad_token_id, label_mean,
        n_aspects=len(A), a_dim=cfg["a_dim"], hidden=cfg["hidden"], dropout=cfg["dropout"],
        n_train_layers=cfg["n_train_layers"], use_rel_logit=cfg["use_rel_logit"],
        attn=cfg["attn"], center=cfg["center_pooler"], temperature=cfg["temperature"],
        score_init=cfg["score_init"]).to(device)
    if cfg.get("gradient_checkpointing"):
        model.backbone.gradient_checkpointing_enable()
    tp = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[model] attn={cfg['attn']} center={cfg['center_pooler']} "
          f"lambda_entropy={cfg['lambda_entropy']}")
    print(f"[model] trainable {tp/1e6:.2f} M / "
          f"{sum(p.numel() for p in model.parameters())/1e6:.2f} M")

    groups = param_groups(model, cfg["lr_encoder"], cfg["lr_new"], cfg["weight_decay"],
                          cfg["pooler_weight_decay"])
    print(f"[opt] groups {[len(g['params']) for g in groups]} "
          f"lrs {[g['lr'] for g in groups]} wd {[g['weight_decay'] for g in groups]}")
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.999), eps=1e-8)

    coll = Collator(tok, cfg["max_len"])
    sampler = BucketSampler(tr.approx, cfg["batch_size"], True, cfg["seed"])
    train_loader = DataLoader(tr, batch_sampler=sampler, collate_fn=coll,
                              num_workers=cfg["num_workers"], pin_memory=True)

    def eval_loader(ds, k):
        sub = ds.subset(subset_indices(len(ds), k, cfg["seed"]))
        return DataLoader(sub, batch_sampler=BucketSampler(sub.approx, cfg["batch_size"] * 2,
                                                           False, cfg["seed"]),
                          collate_fn=coll, num_workers=cfg["num_workers"], pin_memory=True)

    loaders = {"val": eval_loader(va, cfg["eval_subset"]), "test": eval_loader(te, cfg["eval_subset"])}
    accum = cfg["grad_accum"]
    steps_per_epoch = max(1, len(sampler) // accum)
    total = steps_per_epoch * cfg["epochs"]
    warm = max(1, int(cfg["warmup_frac"] * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: s / warm if s < warm else
        0.5 * (1 + math.cos(math.pi * min(1.0, (s - warm) / max(1, total - warm)))))
    print(f"[plan] {len(sampler):,} micro/epoch, {steps_per_epoch:,} steps/epoch, "
          f"{total:,} total, warmup {warm:,}", flush=True)

    run_id = time.strftime("%Y%m%dT%H%M%S")
    logf = open(os.path.join(rd, "log.jsonl"), "a")
    emit = lambda o: (logf.write(json.dumps({"run_id": run_id, **o}) + "\n"), logf.flush())
    print(f"[log] run_id={run_id}")

    best, best_step, ema, ema_e, step, micro, t0 = 1e9, -1, None, None, 0, 0, time.time()

    def do_eval(step, epoch):
        nonlocal best, best_step
        res = {}
        for name, ld in loaders.items():
            r = evaluate(model, ld, device, len(A))
            res[name] = r
            emit({"step": step, "epoch": round(epoch, 4), "split": name, **r,
                  "lr": sched.get_last_lr()[-1], "wall_s": round(time.time() - t0, 1)})
        v = res["val"]
        print(f"[step {step:>6,}] val {v['mse']:.4f} test {res['test']['mse']:.4f} | "
              f"entropy r={v['ent_r']:.3f} j={v['ent_j']:.3f} | "
              f"{(time.time()-t0)/60:.0f} min", flush=True)
        if v["mse"] < best:
            best, best_step = v["mse"], step
            torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(),
                        "step": step, "config": cfg, "val_mse": v["mse"],
                        "label_mean": label_mean.tolist()}, os.path.join(rd, "best.pt"))
        model.train()

    lam = cfg["lambda_entropy"]
    model.train()
    for ep in range(cfg["epochs"]):
        sampler.set_epoch(ep)
        for ids, am, y in train_loader:
            ids, am, y = ids.to(device, non_blocking=True), am.to(device, non_blocking=True), y.to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                yh, aR, aJ, mR, mJ = model(ids, am, return_attn=True)
            yh = yh.float()
            m = torch.isfinite(y)
            # no clamping inside the loss: it would zero the gradient exactly when
            # the prediction is out of range, which is when it is most needed
            mse = (((yh - torch.nan_to_num(y)) ** 2) * m).sum() / m.sum().clamp(min=1)
            ent = 0.5 * (attention_entropy(aR.float(), mR) + attention_entropy(aJ.float(), mJ))
            loss = mse + lam * ent
            (loss / accum).backward()
            micro += 1

            if micro % accum == 0:
                torch.nn.utils.clip_grad_norm_(
                    [p for g in opt.param_groups for p in g["params"]], cfg["grad_clip"])
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                step += 1
                mv, ev = mse.item(), ent.item()
                ema = mv if ema is None else cfg["ema_decay"] * ema + (1 - cfg["ema_decay"]) * mv
                ema_e = ev if ema_e is None else cfg["ema_decay"] * ema_e + (1 - cfg["ema_decay"]) * ev
                if step % cfg["log_every"] == 0:
                    emit({"step": step, "epoch": round(ep + micro / max(1, len(sampler)), 4),
                          "split": "train", "mse": ema, "entropy": ema_e,
                          "lr": sched.get_last_lr()[-1], "wall_s": round(time.time() - t0, 1)})
                if step % cfg["eval_every"] == 0:
                    do_eval(step, ep + micro / max(1, len(sampler)))
        do_eval(step, ep + 1.0)

    print(f"\n[done] best val MSE {best:.4f} @ step {best_step:,} "
          f"({(time.time()-t0)/3600:.2f} h)", flush=True)

    ck = torch.load(os.path.join(rd, "best.pt"), weights_only=False)
    model.load_state_dict(ck["model"])
    final = {"best_step": best_step, "best_val_mse": best, "trainable_params": int(tp),
             "config": cfg,
             "baseline_mse_train_variance": np.nanvar(
                 np.where(tr.missing, np.nan, tr.y), axis=0).tolist()}
    for name, ds in (("train", tr), ("validation", va), ("test", te)):
        final[name] = evaluate(model, eval_loader(ds, cfg["eval_subset"] if name == "train" else 0),
                               device, len(A))
    json.dump(final, open(os.path.join(rd, "results.json"), "w"), indent=2)

    print("\n" + "=" * 100)
    print(f"{'MSE':<14s}" + "".join(f"{a[:20]:>22s}" for a in A) + f"{'mean':>10s}")
    for n in ("train", "validation", "test"):
        r = final[n]
        print(f"{n:<14s}" + "".join(f"{x:>22.4f}" for x in r["mse_per_aspect"])
              + f"{np.mean(r['mse_per_aspect']):>10.4f}")
    print(f"{'baseline':<14s}" + "".join(f"{x:>22.4f}" for x in final["baseline_mse_train_variance"]))
    print(f"\nattention entropy (1.0 = uniform = Phase 3 collapse): "
          f"resume {final['validation']['ent_r']:.4f}  jd {final['validation']['ent_j']:.4f}")
    print(f"\nwrote {rd}/results.json")


if __name__ == "__main__":
    main()
