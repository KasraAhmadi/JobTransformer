#!/usr/bin/env python3
"""Render a 2D diversity plot for one embedded pool.

Uses the projection written by cluster_project.py. UMAP is shown by default
because it makes local text-embedding structure more legible than raw PCA; PCA2
can still be plotted with --method pca.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

# Data locations are shared across the pipeline; see paths.py.
from paths import INDEX_DIR, PLOT_DIR  # noqa: E402

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pool", required=True, choices=["resumes", "job_descriptions"])
    ap.add_argument("--method", choices=["umap", "pca"], default="umap")
    ap.add_argument("--dpi", type=int, default=220)
    args = ap.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    proj = np.load(INDEX_DIR / f"{args.pool}.projection.npz")
    xy = proj["xy"] if args.method == "umap" else proj["pca2"]
    labels = proj["labels"]

    clusters_path = INDEX_DIR / f"{args.pool}.clusters.json"
    cluster_meta = json.loads(clusters_path.read_text(encoding="utf-8"))
    label_terms = {
        c["cluster"]: ", ".join(c["top_terms"][:3]) or f"cluster {c['cluster']}"
        for c in cluster_meta["clusters"]
    }

    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    out = PLOT_DIR / f"{args.pool}.{args.method}.png"

    fig, ax = plt.subplots(figsize=(11, 8.5), constrained_layout=True)
    scatter = ax.scatter(
        xy[:, 0],
        xy[:, 1],
        c=labels,
        s=1.4,
        alpha=0.35,
        linewidths=0,
        cmap="tab20",
        rasterized=True,
    )
    ax.set_title(
        f"{args.pool.replace('_', ' ').title()} diversity ({args.method.upper()}, "
        f"{len(xy):,}/{cluster_meta['count']:,} plotted)"
    )
    ax.set_xlabel(f"{args.method.upper()} 1")
    ax.set_ylabel(f"{args.method.upper()} 2")
    ax.grid(alpha=0.18, linewidth=0.5)

    handles, values = scatter.legend_elements(num=None)
    legend_labels = [label_terms.get(int(v.strip("$\\mathdefault{}")), v) for v in values]
    ax.legend(
        handles,
        legend_labels,
        title="Clusters",
        loc="center left",
        bbox_to_anchor=(1.01, 0.5),
        markerscale=6,
        frameon=False,
        fontsize=8,
    )
    fig.savefig(out, dpi=args.dpi)
    print(f"[write] {out}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
