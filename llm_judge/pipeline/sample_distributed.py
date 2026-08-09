#!/usr/bin/env python3
"""Create a distributed, near-duplicate-pruned JSON sample for one pool.

The sampler is intentionally conservative:
  * cluster quotas flatten the largest topical regions without making tiny
    clusters dominate;
  * source caps prevent one upstream dataset from filling a cluster;
  * near-duplicate pruning uses cosine in the same normalized embedding space
    as the FAISS index.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

# Data locations are shared across the pipeline; see paths.py.
from paths import DATA_STORE, INDEX_DIR, SAMPLED_DIR  # noqa: E402

ROOT = DATA_STORE

OUT_DIR = SAMPLED_DIR

def iter_records(path: Path):
    with path.open("r", encoding="utf-8") as fh:
        first = fh.readline().strip()
        if first != "[":
            fh.seek(0)
            yield from json.load(fh)
            return
        for line in fh:
            line = line.strip().rstrip(",")
            if line and line != "]":
                yield json.loads(line)

def load_records(pool: str) -> list[dict]:
    return list(iter_records(ROOT / f"{pool}.json"))

def choose_threshold(vectors: np.ndarray, probe_size: int, seed: int = 0) -> tuple[float, dict]:
    import faiss

    rng = np.random.default_rng(seed)
    probe = rng.choice(vectors.shape[0], size=min(probe_size, vectors.shape[0]), replace=False)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    sims, _ = index.search(vectors[probe], 2)
    nn = sims[:, 1]

    hist, edges = np.histogram(nn, bins=100, range=(0.70, 1.0))
    centers = (edges[:-1] + edges[1:]) / 2
    tail = np.flatnonzero((centers >= 0.88) & (centers <= 0.995))
    threshold = 0.95
    if tail.size:
        # Pick the quietest bin before the exact/near-exact duplicate tail.
        quiet = tail[np.argmin(hist[tail])]
        threshold = float(np.clip(centers[quiet], 0.92, 0.975))

    stats = {
        "probe_size": int(probe.size),
        "threshold": round(threshold, 4),
        "nn_cosine_p50": round(float(np.percentile(nn, 50)), 4),
        "nn_cosine_p90": round(float(np.percentile(nn, 90)), 4),
        "nn_cosine_p95": round(float(np.percentile(nn, 95)), 4),
        "nn_cosine_p99": round(float(np.percentile(nn, 99)), 4),
        "near_duplicate_rate": round(float((nn >= threshold).mean()), 4),
    }
    return threshold, stats

def quotas(labels: np.ndarray, target: int) -> dict[int, int]:
    counts = Counter(labels.tolist())
    weights = {c: math.sqrt(n) for c, n in counts.items()}
    total_weight = sum(weights.values())
    raw = {c: target * w / total_weight for c, w in weights.items()}
    q = {c: min(counts[c], int(math.floor(v))) for c, v in raw.items()}
    remainder = target - sum(q.values())
    for c, _ in sorted(raw.items(), key=lambda kv: kv[1] - math.floor(kv[1]), reverse=True):
        if remainder <= 0:
            break
        if q[c] < counts[c]:
            q[c] += 1
            remainder -= 1
    return q

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pool", required=True, choices=["resumes", "job_descriptions"])
    ap.add_argument("--target", type=int, default=50_000)
    ap.add_argument("--threshold", type=float)
    ap.add_argument("--threshold-probe", type=int, default=30_000)
    ap.add_argument("--source-cap", type=float, default=0.45)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    vectors = np.load(INDEX_DIR / f"{args.pool}.vectors.npy")
    labels = np.load(INDEX_DIR / f"{args.pool}.projection.npz")["all_labels"]
    records = load_records(args.pool)
    if len(records) != len(vectors):
        raise RuntimeError(f"record/vector count mismatch: {len(records)} vs {len(vectors)}")

    threshold, threshold_stats = (
        (args.threshold, {"threshold": args.threshold, "method": "user"})
        if args.threshold is not None
        else choose_threshold(vectors, args.threshold_probe, args.seed)
    )
    target = min(args.target, len(records))
    cluster_quota = quotas(labels, target)
    rng = np.random.default_rng(args.seed)

    by_cluster: dict[int, list[int]] = defaultdict(list)
    for i, label in enumerate(labels.tolist()):
        by_cluster[label].append(i)

    selected: list[int] = []
    selected_by_cluster = Counter()
    selected_by_source = Counter()
    source_cap_abs = max(1, int(args.source_cap * target))
    import faiss

    for cluster, quota in sorted(cluster_quota.items(), key=lambda kv: kv[1], reverse=True):
        rows = np.array(by_cluster[cluster], dtype=np.int64)
        rng.shuffle(rows)
        cluster_index = faiss.IndexFlatIP(vectors.shape[1])
        cluster_selected: list[np.ndarray] = []
        checked = 0
        for row in rows:
            if selected_by_cluster[cluster] >= quota:
                break
            checked += 1
            source = records[int(row)]["source"]
            if selected_by_source[source] >= source_cap_abs:
                continue
            v = vectors[int(row)]
            if cluster_index.ntotal:
                sims, _ = cluster_index.search(v.reshape(1, -1), 1)
                if float(sims[0, 0]) >= threshold:
                    continue
            selected_vec = v.reshape(1, -1).astype(np.float32, copy=False)
            cluster_index.add(selected_vec)
            cluster_selected.append(selected_vec)
            selected.append(int(row))
            selected_by_cluster[cluster] += 1
            selected_by_source[source] += 1
        print(
            f"[cluster {cluster}] selected {selected_by_cluster[cluster]:,}/"
            f"{quota:,} from {checked:,} candidates",
            flush=True,
        )

    # Second pass: if source caps and duplicate pruning underfilled the target,
    # continue globally with the same threshold. This preserves the main quotas
    # while avoiding unnecessarily small outputs when only a few clusters are
    # duplicate-heavy.
    if len(selected) < target:
        global_index = faiss.IndexFlatIP(vectors.shape[1])
        if selected:
            global_index.add(vectors[np.array(selected, dtype=np.int64)])
        selected_set = set(selected)
        order = np.arange(len(records), dtype=np.int64)
        rng.shuffle(order)
        for row in order:
            if len(selected) >= target:
                break
            row = int(row)
            if row in selected_set:
                continue
            source = records[row]["source"]
            if selected_by_source[source] >= source_cap_abs:
                continue
            v = vectors[row]
            if global_index.ntotal:
                sims, _ = global_index.search(v.reshape(1, -1), 1)
                if float(sims[0, 0]) >= threshold:
                    continue
            global_index.add(v.reshape(1, -1).astype(np.float32, copy=False))
            selected.append(int(row))
            selected_set.add(row)
            selected_by_cluster[int(labels[row])] += 1
            selected_by_source[source] += 1
        print(f"[fill] selected {len(selected):,}/{target:,}", flush=True)

    selected.sort()
    out_records = [records[i] for i in selected]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_json = OUT_DIR / f"{args.pool}.distributed.json"
    out_meta = OUT_DIR / f"{args.pool}.distributed.meta.json"
    out_json.write_text(json.dumps(out_records, ensure_ascii=False, indent=2), encoding="utf-8")
    out_meta.write_text(
        json.dumps(
            {
                "pool": args.pool,
                "input_count": len(records),
                "target": target,
                "selected_count": len(selected),
                "model_vectors": str(INDEX_DIR / f"{args.pool}.vectors.npy"),
                "near_duplicate_threshold": threshold_stats,
                "cluster_quota": {str(k): v for k, v in sorted(cluster_quota.items())},
                "selected_by_cluster": {
                    str(k): v for k, v in sorted(selected_by_cluster.items())
                },
                "selected_by_source": [
                    {"source": s, "n": n} for s, n in selected_by_source.most_common()
                ],
                "source_cap_fraction": args.source_cap,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[write] {out_json} ({len(selected):,}/{len(records):,})")
    print(f"[write] {out_meta}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
