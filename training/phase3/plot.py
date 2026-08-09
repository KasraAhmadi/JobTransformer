#!/usr/bin/env python3
"""Phase 3 sec 6 -- rebuild both plots from log.jsonl alone, no retraining."""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COL = {"train": "#9aa0a6", "val": "#1a73e8", "test": "#137333"}


def main(rd, run_id=None):
    recs = [json.loads(l) for l in open(os.path.join(rd, "log.jsonl"))]
    # the log is append-only across reruns; plot one run at a time
    ids = [r["run_id"] for r in recs if "run_id" in r]
    if ids:
        run_id = run_id or ids[-1]
        recs = [r for r in recs if r.get("run_id") == run_id]
        others = len(set(ids)) - 1
        print(f"plotting run_id={run_id}" + (f" ({others} older run(s) in log, skipped)" if others else ""))
    ev = {k: [] for k in COL}
    for o in recs:
        if o.get("split") in ev:
            ev[o["split"]].append(o)
    for k in ev:
        ev[k].sort(key=lambda o: o["step"])

    aspects = json.load(open(os.path.join(rd, "config_used.json")))["aspects"]
    best_step = None
    rp = os.path.join(rd, "results.json")
    if os.path.exists(rp):
        best_step = json.load(open(rp)).get("best_step")

    # ---- 1. loss curves -------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for k in ("train", "val", "test"):
        if ev[k]:
            ax.plot([o["step"] for o in ev[k]], [o["mse"] for o in ev[k]],
                    label=k, color=COL[k], lw=1.1 if k == "train" else 1.7,
                    alpha=0.8 if k == "train" else 1.0)
    seen = set()
    for o in ev["train"]:
        e = int(o.get("epoch", 0))
        if e >= 1 and e not in seen:
            seen.add(e); ax.axvline(o["step"], color="0.85", ls="--", lw=0.8, zorder=0)
    if best_step is not None:
        ax.axvline(best_step, color="crimson", ls=":", lw=1.6, label=f"selected @ {best_step:,}")
    ax.set_xlabel("optimizer step"); ax.set_ylabel("MSE, raw [1,5] units")
    ax.set_title("Loss curves")
    ax.legend(); ax.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(os.path.join(rd, "loss_curves.png"), dpi=150)
    plt.close(fig)

    # ---- 2. per-aspect --------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    for t, a in enumerate(aspects):
        ax = axes[t // 2][t % 2]
        for k in ("val", "test"):
            pts = [(o["step"], o["mse_per_aspect"][t]) for o in ev[k] if "mse_per_aspect" in o]
            if pts:
                ax.plot([p[0] for p in pts], [p[1] for p in pts], label=k, color=COL[k], lw=1.5)
        if best_step is not None:
            ax.axvline(best_step, color="crimson", ls=":", lw=1.2)
        ax.set_title(a); ax.grid(alpha=0.25)
        if t == 0:
            ax.legend(fontsize=8)
        if t >= 2:
            ax.set_xlabel("optimizer step")
        if t % 2 == 0:
            ax.set_ylabel("MSE, raw [1,5]")
    fig.suptitle("Per-aspect MSE")
    fig.tight_layout(); fig.savefig(os.path.join(rd, "mse_per_aspect.png"), dpi=150)
    plt.close(fig)
    print(f"wrote {rd}/loss_curves.png and {rd}/mse_per_aspect.png")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else
         "/home/kasra_research/JobTransformer/training/phase3/runs/phase3_seed42",
         sys.argv[2] if len(sys.argv) > 2 else None)
