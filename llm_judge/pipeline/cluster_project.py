#!/usr/bin/env python3
"""Cluster a pool's vectors and project them to 2D for plotting.

    .venv/bin/python cluster_project.py --pool resumes

Two separate things happen here, on purpose:

  * **Clustering runs on the full pool, in the original 768-d space.** Cluster
    assignments feed sampling decisions later, so they must not inherit
    distortion from a 2D projection.
  * **The 2D projection is for the human eye only.** It is fit on a subsample
    when the pool is large, because UMAP on a few hundred thousand points costs
    far more wall clock than the picture is worth, and density structure is
    identical at 120k points.

Also reports the numbers that actually matter for pair selection: how
concentrated the pool is, and what fraction of it is near-duplicate.

Outputs, under index/:
    <pool>.projection.npz   xy coords, cluster ids, and the sampled row indices
    <pool>.clusters.json    per-cluster size, top terms, source mix, diversity stats
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

# Data locations are shared across the pipeline; see paths.py.
from paths import DATA_STORE, INDEX_DIR  # noqa: E402

ROOT = DATA_STORE

# Plotting more than this many points is wasted: the marks overlap into the
# same density field, and UMAP's cost grows faster than the insight.
PLOT_SAMPLE_CAP = 120_000
# Near-duplicate threshold on cosine. 0.95 is deliberately strict -- these are
# documents that would teach a student model almost nothing new as a second
# example, and would inflate any eval that happened to straddle them.
NEAR_DUP_COSINE = 0.95

def load_texts_and_sources(pool: str) -> tuple[list[str], list[str]]:
    """Re-read the pool file for text (term labelling) and source (mix stats)."""
    texts, sources = [], []
    path = ROOT / f"{pool}.json"
    with path.open("r", encoding="utf-8") as fh:
        first = fh.readline().strip()
        if first != "[":
            fh.seek(0)
            for rec in json.load(fh):
                texts.append(rec["text"])
                sources.append(rec["source"])
            return texts, sources
        for line in fh:
            line = line.strip().rstrip(",")
            if not line or line == "]":
                continue
            rec = json.loads(line)
            texts.append(rec["text"])
            sources.append(rec["source"])
    return texts, sources

def top_terms_per_cluster(texts, labels, k, per_cluster_sample=400, top_n=6):
    """Label each cluster with its most distinctive words.

    TF-IDF is fit on a sample per cluster rather than the whole pool: the point
    is a human-readable tag for a facet title, and a few hundred documents fix
    that reliably at a fraction of the cost.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer

    rng = np.random.default_rng(0)
    docs, doc_cluster = [], []
    for c in range(k):
        rows = np.flatnonzero(labels == c)
        if rows.size == 0:
            continue
        take = rng.choice(rows, size=min(per_cluster_sample, rows.size), replace=False)
        for r in take:
            # Head of the document carries the title/summary; the tail is
            # usually boilerplate (EEO statements, benefit lists).
            docs.append(texts[r][:1200])
            doc_cluster.append(c)

    vec = TfidfVectorizer(
        max_features=40000, stop_words="english", ngram_range=(1, 2), min_df=3
    )
    X = vec.fit_transform(docs)
    terms = np.array(vec.get_feature_names_out())
    doc_cluster = np.array(doc_cluster)

    labels_out = {}
    for c in range(k):
        rows = np.flatnonzero(doc_cluster == c)
        if rows.size == 0:
            labels_out[c] = []
            continue
        mean_in = np.asarray(X[rows].mean(axis=0)).ravel()
        others = np.flatnonzero(doc_cluster != c)
        mean_out = np.asarray(X[others].mean(axis=0)).ravel() if others.size else 0
        # Distinctiveness, not raw frequency: subtracting the rest of the pool
        # stops every cluster being labelled "experience, team, work".
        score = mean_in - mean_out
        labels_out[c] = terms[np.argsort(score)[::-1][:top_n]].tolist()
    return labels_out

def diversity_stats(vectors: np.ndarray, sample: int = 20_000) -> dict:
    """Spread and near-duplicate rate -- the two numbers pair selection needs."""
    import faiss

    rng = np.random.default_rng(0)
    n = vectors.shape[0]
    probe = rng.choice(n, size=min(sample, n), replace=False)

    centroid = vectors.mean(axis=0)
    centroid /= np.linalg.norm(centroid) + 1e-12
    to_centroid = vectors[probe] @ centroid

    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    # k=2 because the first hit is always the query itself.
    sims, _ = index.search(vectors[probe], 2)
    nn = sims[:, 1]

    return {
        "mean_cosine_to_centroid": float(to_centroid.mean()),
        "p10_cosine_to_centroid": float(np.percentile(to_centroid, 10)),
        "p90_cosine_to_centroid": float(np.percentile(to_centroid, 90)),
        "mean_nearest_neighbor_cosine": float(nn.mean()),
        "median_nearest_neighbor_cosine": float(np.median(nn)),
        f"near_duplicate_rate_at_{NEAR_DUP_COSINE}": float((nn >= NEAR_DUP_COSINE).mean()),
        "probe_size": int(probe.size),
    }

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pool", required=True, choices=["resumes", "job_descriptions"])
    ap.add_argument("--clusters", type=int, default=8)
    ap.add_argument("--pca-dims", type=int, default=50)
    ap.add_argument("--sample", type=int, default=PLOT_SAMPLE_CAP)
    args = ap.parse_args()

    import faiss
    from sklearn.decomposition import PCA

    vectors = np.load(INDEX_DIR / f"{args.pool}.vectors.npy")
    n = vectors.shape[0]
    print(f"[load] {args.pool}: {n:,} x {vectors.shape[1]}")

    # --- cluster on the full pool, full dimensionality ---------------------
    t0 = time.perf_counter()
    km = faiss.Kmeans(
        vectors.shape[1], args.clusters, niter=25, seed=0, verbose=False, spherical=True
    )
    km.train(vectors)
    _, labels = km.index.search(vectors, 1)
    labels = labels.ravel()
    print(f"[kmeans] k={args.clusters} in {time.perf_counter()-t0:.1f}s")

    # --- diversity ---------------------------------------------------------
    stats = diversity_stats(vectors)
    print(f"[stats] near-dup rate {stats[f'near_duplicate_rate_at_{NEAR_DUP_COSINE}']:.1%}"
          f"  mean NN cos {stats['mean_nearest_neighbor_cosine']:.3f}")

    # --- 2D projection for the picture -------------------------------------
    rng = np.random.default_rng(0)
    sample_idx = (
        np.sort(rng.choice(n, size=args.sample, replace=False)) if n > args.sample
        else np.arange(n)
    )
    sub = vectors[sample_idx]

    t0 = time.perf_counter()
    pca = PCA(n_components=min(args.pca_dims, sub.shape[1]), random_state=0)
    reduced = pca.fit_transform(sub)
    var = float(pca.explained_variance_ratio_.sum())
    print(f"[pca] {args.pca_dims}d keeps {var:.1%} variance in {time.perf_counter()-t0:.1f}s")

    # PCA alone gives a single fuzzy blob for text embeddings -- it is a linear
    # projection of a manifold that is not linear. It is kept as the UMAP input
    # (denoises and speeds up the neighbour graph) and saved so the plot can
    # show both, but UMAP is what makes the structure legible.
    t0 = time.perf_counter()
    import umap

    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=30,
        min_dist=0.05,
        metric="cosine",
        random_state=0,
        low_memory=True,
        verbose=True,
    )
    xy = reducer.fit_transform(reduced)
    print(f"[umap] {sub.shape[0]:,} points in {(time.perf_counter()-t0)/60:.1f} min")

    # --- labels + composition ---------------------------------------------
    texts, sources = load_texts_and_sources(args.pool)
    terms = top_terms_per_cluster(texts, labels, args.clusters)

    clusters = []
    for c in range(args.clusters):
        rows = np.flatnonzero(labels == c)
        mix = Counter(sources[r] for r in rows).most_common(3)
        clusters.append(
            {
                "cluster": int(c),
                "size": int(rows.size),
                "share": round(float(rows.size / n), 4),
                "top_terms": terms.get(c, []),
                "top_sources": [{"source": s, "n": int(v)} for s, v in mix],
            }
        )
    clusters.sort(key=lambda d: -d["size"])

    np.savez_compressed(
        INDEX_DIR / f"{args.pool}.projection.npz",
        xy=xy.astype(np.float32),
        pca2=reduced[:, :2].astype(np.float32),
        labels=labels[sample_idx].astype(np.int16),
        sample_idx=sample_idx.astype(np.int64),
        all_labels=labels.astype(np.int16),
    )
    (INDEX_DIR / f"{args.pool}.clusters.json").write_text(
        json.dumps(
            {
                "pool": args.pool,
                "count": n,
                "k": args.clusters,
                "plotted_points": int(sample_idx.size),
                "pca_variance_retained": round(var, 4),
                "diversity": stats,
                "source_mix": [
                    {"source": s, "n": v} for s, v in Counter(sources).most_common()
                ],
                "clusters": clusters,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[write] index/{args.pool}.{{projection.npz,clusters.json}}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
