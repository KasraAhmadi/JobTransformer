#!/usr/bin/env python3
"""Generate resume-JD candidate pairs from the filtered distributed pools.

Pairs are generated for LLM judging, not final labels. The cosine bands create
difficulty strata from the encoder space:

  * high: nearest JD candidates with cosine >= 0.60
  * mid: random JD probes filtered to 0.50 <= cosine < 0.60
  * hard_low: random JD probes filtered to 0.40 <= cosine < 0.50
  * random: pure uniform JD negatives, not score-filtered

The JD-side pass adds top resumes per JD so every JD is represented.
"""

from __future__ import annotations

import argparse
import gzip
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

# Data locations are shared across the pipeline; see paths.py.
from paths import INDEX_DIR, PAIRS_DIR, SAMPLED_DIR  # noqa: E402

OUT_DIR = PAIRS_DIR

def load_sampled(pool: str) -> tuple[list[dict], np.ndarray]:
    records = json.loads((SAMPLED_DIR / f"{pool}.distributed.json").read_text(encoding="utf-8"))
    ids = json.loads((INDEX_DIR / f"{pool}.ids.json").read_text(encoding="utf-8"))
    id_to_row = {doc_id: i for i, doc_id in enumerate(ids)}
    rows = np.array([id_to_row[r["id"]] for r in records], dtype=np.int64)
    return records, rows

def sample_score_band(
    *,
    rvec: np.ndarray,
    jd_vecs: np.ndarray,
    rng: np.random.Generator,
    need: int,
    low: float,
    high: float,
    excluded: set[int],
    probe_size: int,
    max_rounds: int,
) -> list[tuple[int, float]]:
    picked: list[tuple[int, float]] = []
    seen = set(excluded)
    for _ in range(max_rounds):
        if len(picked) >= need:
            break
        cand = rng.integers(0, jd_vecs.shape[0], size=probe_size)
        cand = np.array([int(c) for c in cand if int(c) not in seen], dtype=np.int64)
        if cand.size == 0:
            continue
        scores = jd_vecs[cand] @ rvec
        ok = np.flatnonzero((scores >= low) & (scores < high))
        rng.shuffle(ok)
        for pos in ok:
            jd_i = int(cand[pos])
            if jd_i in seen:
                continue
            score = float(scores[pos])
            picked.append((jd_i, score))
            seen.add(jd_i)
            if len(picked) >= need:
                break
    return picked

def sample_random(
    *,
    rvec: np.ndarray,
    jd_vecs: np.ndarray,
    rng: np.random.Generator,
    need: int,
    excluded: set[int],
) -> list[tuple[int, float]]:
    picked: list[tuple[int, float]] = []
    seen = set(excluded)
    while len(picked) < need:
        jd_i = int(rng.integers(0, jd_vecs.shape[0]))
        if jd_i in seen:
            continue
        score = float(jd_vecs[jd_i] @ rvec)
        picked.append((jd_i, score))
        seen.add(jd_i)
    return picked

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--high-per-resume", type=int, default=5)
    ap.add_argument("--mid-per-resume", type=int, default=5)
    ap.add_argument("--low-per-resume", type=int, default=3)
    ap.add_argument("--random-per-resume", type=int, default=2)
    ap.add_argument("--jd-top-resumes", type=int, default=3)
    ap.add_argument("--high-min", type=float, default=0.60)
    ap.add_argument("--mid-min", type=float, default=0.50)
    ap.add_argument("--low-min", type=float, default=0.40)
    ap.add_argument("--random-probe-size", type=int, default=192)
    ap.add_argument("--random-probe-rounds", type=int, default=12)
    ap.add_argument("--high-search-k", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if not (args.low_min < args.mid_min < args.high_min):
        raise ValueError("Expected low_min < mid_min < high_min")

    import faiss

    started = time.perf_counter()
    rng = np.random.default_rng(args.seed)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("[load] sampled records and vectors", flush=True)
    resume_records, resume_rows = load_sampled("resumes")
    jd_records, jd_rows = load_sampled("job_descriptions")
    resume_vecs = np.load(INDEX_DIR / "resumes.vectors.npy")[resume_rows].astype(np.float32)
    jd_vecs = np.load(INDEX_DIR / "job_descriptions.vectors.npy")[jd_rows].astype(np.float32)
    n_resumes, n_jds = resume_vecs.shape[0], jd_vecs.shape[0]
    print(f"[load] resumes={n_resumes:,} jds={n_jds:,}", flush=True)

    jd_index = faiss.IndexFlatIP(jd_vecs.shape[1])
    jd_index.add(jd_vecs)
    resume_index = faiss.IndexFlatIP(resume_vecs.shape[1])
    resume_index.add(resume_vecs)

    ids_path = OUT_DIR / "pairs.ids.jsonl"
    full_path = OUT_DIR / "pairs.full.jsonl.gz"
    meta_path = OUT_DIR / "pairs.meta.json"

    seen_pairs: set[tuple[int, int]] = set()
    pair_counts = Counter()
    fallback_counts = Counter()
    resume_coverage = np.zeros(n_resumes, dtype=np.int32)
    jd_coverage = np.zeros(n_jds, dtype=np.int32)
    score_samples: dict[str, list[float]] = {
        "resume_high": [],
        "resume_mid": [],
        "resume_hard_low": [],
        "resume_random": [],
        "jd_anchor_top": [],
    }
    pair_id = 0

    def write_pair(ids_fh, full_fh, *, resume_i: int, jd_i: int, score: float, band: str, anchor: str, fallback: bool = False):
        nonlocal pair_id
        key = (resume_i, jd_i)
        if key in seen_pairs:
            return False
        seen_pairs.add(key)
        pair_id += 1
        resume = resume_records[resume_i]
        jd = jd_records[jd_i]
        compact = {
            "pair_id": f"pair:{pair_id:09d}",
            "resume_sample_index": resume_i,
            "jd_sample_index": jd_i,
            "resume_id": resume["id"],
            "jd_id": jd["id"],
            "resume_source": resume["source"],
            "jd_source": jd["source"],
            "cosine": round(float(score), 6),
            "band": band,
            "anchor": anchor,
            "fallback": fallback,
        }
        ids_fh.write(json.dumps(compact, ensure_ascii=False) + "\n")
        full = {
            **compact,
            "resume_text": resume["text"],
            "jd_text": jd["text"],
        }
        full_fh.write(json.dumps(full, ensure_ascii=False) + "\n")
        pair_counts[f"{anchor}:{band}"] += 1
        if fallback:
            fallback_counts[f"{anchor}:{band}"] += 1
        resume_coverage[resume_i] += 1
        jd_coverage[jd_i] += 1
        sample_key = f"{anchor}_{band}" if anchor == "resume" else "jd_anchor_top"
        if sample_key in score_samples and len(score_samples[sample_key]) < 100_000:
            score_samples[sample_key].append(float(score))
        return True

    with ids_path.open("w", encoding="utf-8") as ids_fh, gzip.open(
        full_path, "wt", encoding="utf-8", compresslevel=3
    ) as full_fh:
        print("[resume-side] generating banded JD candidates", flush=True)
        for start in range(0, n_resumes, args.batch_size):
            end = min(start + args.batch_size, n_resumes)
            sims, inds = jd_index.search(resume_vecs[start:end], args.high_search_k)
            for offset, resume_i in enumerate(range(start, end)):
                rvec = resume_vecs[resume_i]
                selected_for_resume: set[int] = set()

                high = [
                    (int(jd_i), float(score))
                    for jd_i, score in zip(inds[offset], sims[offset])
                    if float(score) >= args.high_min
                ]
                if len(high) < args.high_per_resume:
                    fallback_counts["resume:high_candidates_below_band"] += (
                        args.high_per_resume - len(high)
                    )
                    used = {jd_i for jd_i, _ in high}
                    for jd_i, score in zip(inds[offset], sims[offset]):
                        jd_i = int(jd_i)
                        if jd_i in used:
                            continue
                        high.append((jd_i, float(score)))
                        used.add(jd_i)
                        if len(high) >= args.high_per_resume:
                            break
                for jd_i, score in high[: args.high_per_resume]:
                    selected_for_resume.add(jd_i)
                    write_pair(
                        ids_fh,
                        full_fh,
                        resume_i=resume_i,
                        jd_i=jd_i,
                        score=score,
                        band="high",
                        anchor="resume",
                        fallback=score < args.high_min,
                    )

                mid = sample_score_band(
                    rvec=rvec,
                    jd_vecs=jd_vecs,
                    rng=rng,
                    need=args.mid_per_resume,
                    low=args.mid_min,
                    high=args.high_min,
                    excluded=selected_for_resume,
                    probe_size=args.random_probe_size,
                    max_rounds=args.random_probe_rounds,
                )
                if len(mid) < args.mid_per_resume:
                    fallback_counts["resume:mid_underfilled"] += args.mid_per_resume - len(mid)
                for jd_i, score in mid[: args.mid_per_resume]:
                    selected_for_resume.add(jd_i)
                    write_pair(ids_fh, full_fh, resume_i=resume_i, jd_i=jd_i, score=score, band="mid", anchor="resume")

                low = sample_score_band(
                    rvec=rvec,
                    jd_vecs=jd_vecs,
                    rng=rng,
                    need=args.low_per_resume,
                    low=args.low_min,
                    high=args.mid_min,
                    excluded=selected_for_resume,
                    probe_size=args.random_probe_size,
                    max_rounds=args.random_probe_rounds,
                )
                if len(low) < args.low_per_resume:
                    fallback_counts["resume:hard_low_underfilled"] += args.low_per_resume - len(low)
                for jd_i, score in low[: args.low_per_resume]:
                    selected_for_resume.add(jd_i)
                    write_pair(ids_fh, full_fh, resume_i=resume_i, jd_i=jd_i, score=score, band="hard_low", anchor="resume")

                random_pairs = sample_random(
                    rvec=rvec,
                    jd_vecs=jd_vecs,
                    rng=rng,
                    need=args.random_per_resume,
                    excluded=selected_for_resume,
                )
                for jd_i, score in random_pairs:
                    selected_for_resume.add(jd_i)
                    write_pair(ids_fh, full_fh, resume_i=resume_i, jd_i=jd_i, score=score, band="random", anchor="resume")

            if end == n_resumes or end % 5_000 == 0:
                rate = end / (time.perf_counter() - started)
                print(f"  resumes {end:>7,}/{n_resumes:,}  {rate:6.1f} resume/s  pairs={pair_id:,}", flush=True)

        print("[jd-side] adding top resumes per JD", flush=True)
        for start in range(0, n_jds, args.batch_size):
            end = min(start + args.batch_size, n_jds)
            sims, inds = resume_index.search(jd_vecs[start:end], args.jd_top_resumes)
            for offset, jd_i in enumerate(range(start, end)):
                for resume_i, score in zip(inds[offset], sims[offset]):
                    write_pair(
                        ids_fh,
                        full_fh,
                        resume_i=int(resume_i),
                        jd_i=jd_i,
                        score=float(score),
                        band="top_resume_for_jd",
                        anchor="jd",
                    )
            if end == n_jds or end % 10_000 == 0:
                print(f"  jds {end:>7,}/{n_jds:,}  pairs={pair_id:,}", flush=True)

    def score_summary(values: list[float]) -> dict:
        if not values:
            return {}
        arr = np.asarray(values, dtype=np.float32)
        return {
            "n_sampled": int(arr.size),
            "min": round(float(arr.min()), 4),
            "p10": round(float(np.percentile(arr, 10)), 4),
            "p50": round(float(np.percentile(arr, 50)), 4),
            "p90": round(float(np.percentile(arr, 90)), 4),
            "max": round(float(arr.max()), 4),
        }

    meta = {
        "created_by": "generate_pairs.py",
        "resume_count": n_resumes,
        "jd_count": n_jds,
        "pair_count": pair_id,
        "outputs": {
            "ids_jsonl": str(ids_path),
            "full_text_jsonl_gz": str(full_path),
        },
        "bands": {
            "high": {"min_inclusive": args.high_min, "max_exclusive": 1.0, "per_resume": args.high_per_resume},
            "mid": {"min_inclusive": args.mid_min, "max_exclusive": args.high_min, "per_resume": args.mid_per_resume},
            "hard_low": {"min_inclusive": args.low_min, "max_exclusive": args.mid_min, "per_resume": args.low_per_resume},
            "random": {"method": "uniform JD sample, no score filter", "per_resume": args.random_per_resume},
            "jd_anchor": {"method": "top resumes per JD", "per_jd": args.jd_top_resumes},
        },
        "pair_counts": dict(pair_counts),
        "fallback_counts": dict(fallback_counts),
        "coverage": {
            "resumes_with_at_least_one_pair": int((resume_coverage > 0).sum()),
            "jds_with_at_least_one_pair": int((jd_coverage > 0).sum()),
            "min_pairs_per_resume": int(resume_coverage.min()),
            "median_pairs_per_resume": float(np.median(resume_coverage)),
            "min_pairs_per_jd": int(jd_coverage.min()),
            "median_pairs_per_jd": float(np.median(jd_coverage)),
        },
        "score_summaries": {k: score_summary(v) for k, v in score_samples.items()},
        "elapsed_minutes": round((time.perf_counter() - started) / 60, 2),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[write] {ids_path}")
    print(f"[write] {full_path}")
    print(f"[write] {meta_path}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
