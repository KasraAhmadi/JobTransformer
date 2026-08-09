#!/usr/bin/env python3
"""Phase 1 -- Data Preparation.

Join, clean, key, deduplicate, split, audit. CPU only.
Outputs train/val/test parquet + split_manifest.json + report.md + report.json.

Deliberately NOT in this script: tokenizer caching (beyond the 20k length-audit
sample), model code, training, metrics, plots.

Two passes over the 1.4 GB gzip is avoided by staging an intermediate parquet:
  pass 1  stream X, join labels, clean, key, write staging parquet chunks
  pass 2  read staging (columnar, fast), dedup + split, write the three files
"""
import argparse, gzip, hashlib, json, os, re, sys, time, unicodedata
from collections import defaultdict

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

os.environ.setdefault("PYTHONHASHSEED", "0")

# ----------------------------------------------------------------- cleaning
BOILER = re.compile(
    r"(equal opportunity employer|we are an equal|reasonable accommodation|"
    r"apply now|click here to apply|cookie policy|privacy policy|"
    r"all qualified applicants will receive)", re.I)

URL = re.compile(r"https?://\S+|www\.\S+")
EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b")
PHONE = re.compile(r"\+?\d[\d\s().-]{7,}\d")
BULLET = re.compile(r"^[\s]*[•▪◦●·*\-–—]+[\s]*", re.M)
CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
HYPH = re.compile(r"(\w)-\n(\w)")
MULTI_NL = re.compile(r"\n{3,}")
SPACES = re.compile("[ \t  -​]+")
REPEAT_P = re.compile(r"([.!?,;:_=~<>|/\\-])\1{3,}")
WS = re.compile(r"\s+")


def clean(text: str) -> str:
    t = unicodedata.normalize("NFKC", text or "")
    t = CTRL.sub(" ", t)
    t = HYPH.sub(r"\1\2", t)
    t = URL.sub(" ", t)
    t = EMAIL.sub(" ", t)
    t = PHONE.sub(" ", t)
    t = BULLET.sub("- ", t)
    t = REPEAT_P.sub(r"\1", t)
    t = SPACES.sub(" ", t)
    t = MULTI_NL.sub("\n\n", t)
    t = "\n".join(line.strip() for line in t.split("\n"))
    return t.strip()


def key(text: str) -> str:
    """Lowercase HERE is correct and deliberate: this is dedup, and it should be
    aggressive so cosmetic variants of the same document collapse. The model
    text stays cased (spec 2.1)."""
    norm = WS.sub(" ", (text or "")).strip().lower()
    return hashlib.sha1(norm.encode()).hexdigest()[:16]


def bucket(k: str, salt: str) -> float:
    h = hashlib.sha1(f"{salt}:{k}".encode()).digest()
    return int.from_bytes(h[:8], "big") / 2 ** 64


def assign(k, salt, cuts):
    u = bucket(k, salt)
    return "train" if u < cuts[0] else ("val" if u < cuts[1] else "test")


def get_path(d, path):
    cur = d
    for p in path.split("."):
        if not isinstance(cur, dict):
            return None
        cur = cur.get(p)
    return cur


SCHEMA = pa.schema([
    ("pair_id", pa.string()), ("resume_key", pa.string()), ("jd_key", pa.string()),
    ("resume_id", pa.string()), ("jd_id", pa.string()),
    ("resume_text", pa.string()), ("jd_text", pa.string()),
    ("requirement_coverage", pa.float32()), ("seniority_fit", pa.float32()),
    ("domain_alignment", pa.float32()), ("ats_keyword_overlap", pa.float32()),
    ("weighted_score", pa.float32()),
    ("n_tok_resume", pa.int32()), ("n_tok_jd", pa.int32()), ("n_tok_pair", pa.int32()),
    # True only on val/test rows whose JD was held out of train entirely, i.e.
    # the pairs where BOTH sides are unseen. Subset flag, not a split.
    ("strict_eval", pa.bool_()),
])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.json"))
    ap.add_argument("--limit", type=int, default=0, help="smoke test: stop after N X lines")
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()
    cfg = json.load(open(args.config))
    if args.out_dir:
        cfg["out_dir"] = args.out_dir
    T = cfg["targets"]
    OUT = cfg["out_dir"]
    os.makedirs(OUT, exist_ok=True)
    stage = os.path.join(OUT, "_staging.parquet")
    rep = {"config": cfg}
    t0 = time.time()

    # =============================================== 1. inspect (spec 1)
    print("=" * 70, "\n1. FIELD PATHS\n", "=" * 70, flush=True)
    raw = {}
    for nm, path in (("X", cfg["inputs"]["X"]), ("Y", cfg["inputs"]["Y"])):
        with gzip.open(path, "rt") as f:
            raw[nm] = json.loads(next(f))
        print(f"--- {nm}: {path}")
        print(json.dumps(raw[nm], indent=2)[:1200], "\n")
    confirmed = {}
    for k, p in cfg["json_paths"].items():
        src = raw[k.split(".")[0]]
        v = get_path(src, p)
        confirmed[k] = {"path": p, "present": v is not None, "example": v if not isinstance(v, str) else v[:60]}
        print(f"  {k:28s} -> {p:34s} present={v is not None}")
    rep["field_paths"] = confirmed
    miss = [k for k, v in confirmed.items() if not v["present"]]
    assert not miss, f"unconfirmed field paths: {miss}"

    # =============================================== 2. labels into RAM
    print("\n" + "=" * 70, "\n2. LABELS\n", "=" * 70, flush=True)
    labels, y_lines, y_dup, y_notok = {}, 0, 0, 0
    with gzip.open(cfg["inputs"]["Y"], "rt") as f:
        for line in f:
            y_lines += 1
            d = json.loads(line)
            pid = d[cfg["json_paths"]["Y.pair_id"]]
            if pid in labels:
                y_dup += 1
                continue
            if not d.get("ok", False):
                y_notok += 1
            v = d.get("verdict") or {}
            vals = []
            for t in T:
                x = v.get(t)
                vals.append(float(x) if isinstance(x, (int, float)) else np.nan)
            ws = v.get("weighted_score")
            labels[pid] = (vals, float(ws) if isinstance(ws, (int, float)) else np.nan,
                           d.get("resume_id"), d.get("jd_id"))
    print(f"y lines {y_lines:,} | duplicate pair_id {y_dup:,} (first kept) | ok=false {y_notok:,}")
    print(f"unique labelled pair_id: {len(labels):,}")
    rep["counts"] = {"y_lines": y_lines, "y_duplicate_pair_id": y_dup, "y_ok_false": y_notok,
                     "y_unique_pair_id": len(labels)}

    # =============================================== 3. pass 1
    print("\n" + "=" * 70, "\n3. PASS 1: clean + key + stage\n", "=" * 70, flush=True)
    n_samp = cfg["length_audit"]["sample_size"]
    samp_thresh = min(1.0, n_samp / max(1, len(labels)))
    writer = pq.ParquetWriter(stage, SCHEMA, compression="zstd")
    chunk, CH = [], cfg["parquet_chunk_rows"]
    x_lines = kept = x_dup = 0
    seen_x = set()
    clean_stats = []          # (before_chars, after_chars) for the impact sample
    clean_examples = []
    boiler_hits = boiler_chars = jd_seen = 0
    len_sample = []           # cleaned text of the 20k audit sample
    id_key_mismatch = {"resume": 0, "jd": 0}
    r_id2key, j_id2key = {}, {}

    def flush():
        nonlocal chunk
        if chunk:
            writer.write_table(pa.Table.from_pylist(chunk, schema=SCHEMA))
            chunk = []

    with gzip.open(cfg["inputs"]["X"], "rt") as f:
        for line in f:
            if args.limit and x_lines >= args.limit:
                break
            x_lines += 1
            if x_lines % 100000 == 0:
                print(f"  {x_lines:,} lines | kept {kept:,} | {time.time()-t0:.0f}s", flush=True)
            d = json.loads(line)
            pid = d["pair_id"]
            if pid in seen_x:
                x_dup += 1
                continue
            seen_x.add(pid)
            lab = labels.get(pid)
            if lab is None:
                continue
            vals, ws, y_rid, y_jid = lab
            rt_raw, jt_raw = d["resume_text"], d["jd_text"]
            rt, jt = clean(rt_raw), clean(jt_raw)
            rk, jk = key(rt), key(jt)
            rid = d.get("resume_id") or y_rid
            jid = d.get("jd_id") or y_jid

            # cross-check: native id vs content hash (spec 1)
            if rid is not None:
                if r_id2key.setdefault(rid, rk) != rk:
                    id_key_mismatch["resume"] += 1
            if jid is not None:
                if j_id2key.setdefault(jid, jk) != jk:
                    id_key_mismatch["jd"] += 1

            jd_seen += 1
            mb = BOILER.findall(jt)
            if mb:
                boiler_hits += 1
                boiler_chars += sum(len(m if isinstance(m, str) else m[0]) for m in mb)

            if kept % 874 == 0 and len(clean_stats) < 1000:
                clean_stats.append((len(rt_raw) + len(jt_raw), len(rt) + len(jt)))
                if len(clean_examples) < 5:
                    clean_examples.append({
                        "pair_id": pid,
                        "resume_before": rt_raw[:1200], "resume_after": rt[:1200],
                        "jd_before": jt_raw[:1200], "jd_after": jt[:1200]})
            if bucket(pid, "lenaudit") < samp_thresh and len(len_sample) < n_samp:
                len_sample.append((pid, rt, jt))

            chunk.append({
                "pair_id": pid, "resume_key": rk, "jd_key": jk,
                "resume_id": rid, "jd_id": jid,
                "resume_text": rt, "jd_text": jt,
                T[0]: vals[0], T[1]: vals[1], T[2]: vals[2], T[3]: vals[3],
                "weighted_score": ws,
                "n_tok_resume": None, "n_tok_jd": None, "n_tok_pair": None,
                "strict_eval": False})
            kept += 1
            if len(chunk) >= CH:
                flush()
    flush()
    writer.close()
    print(f"\nX lines {x_lines:,} | duplicate pair_id in X {x_dup:,} | inner join kept {kept:,}")
    print(f"X rows with no label dropped: {x_lines - x_dup - kept:,}")
    rep["counts"].update({"x_lines": x_lines, "x_duplicate_pair_id": x_dup,
                          "inner_join": kept, "x_unlabelled_dropped": x_lines - x_dup - kept})
    rep["id_vs_hash_mismatch"] = id_key_mismatch
    print(f"native-id vs content-hash mismatches: {id_key_mismatch} "
          f"(one native id mapping to >1 distinct cleaned text)")

    cs = np.array(clean_stats)
    red = 1 - cs[:, 1].sum() / cs[:, 0].sum()
    print(f"\ncleaning impact (n={len(cs)}): mean char reduction {100*red:.2f}% "
          f"({cs[:,0].mean():.0f} -> {cs[:,1].mean():.0f} chars/pair)")
    rep["cleaning"] = {"sample_n": int(len(cs)), "mean_char_reduction_pct": float(100 * red),
                       "chars_before_mean": float(cs[:, 0].mean()),
                       "chars_after_mean": float(cs[:, 1].mean()),
                       "examples": clean_examples}
    rep["boilerplate"] = {"jds_scanned": jd_seen, "jds_with_match": boiler_hits,
                          "pct_jds_with_match": float(100 * boiler_hits / max(1, jd_seen)),
                          "chars_that_would_be_removed": boiler_chars,
                          "applied": False}
    print(f"boilerplate (measured, NOT applied): {boiler_hits:,}/{jd_seen:,} JDs "
          f"({100*boiler_hits/max(1,jd_seen):.2f}%) match; would remove {boiler_chars:,} chars")

    # =============================================== 4. length audit (spec 6)
    print("\n" + "=" * 70, "\n4. LENGTH AUDIT\n", "=" * 70, flush=True)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(cfg["length_audit"]["tokenizer"])
    ntok = {}
    B = 256
    nr, nj = [], []
    for s in range(0, len(len_sample), B):
        part = len_sample[s:s + B]
        R = tok([p[1] for p in part], add_special_tokens=False)["input_ids"]
        J = tok([p[2] for p in part], add_special_tokens=False)["input_ids"]
        for (pid, _, _), r, j in zip(part, R, J):
            ntok[pid] = (len(r), len(j), len(r) + len(j) + 3)
            nr.append(len(r)); nj.append(len(j))
    nr, nj = np.array(nr), np.array(nj)
    npair = nr + nj + 3
    qs = [50, 90, 95, 99, 99.9]
    print(f"sample n={len(nr):,}")
    lenrep = {}
    for nm, a in (("n_tok_resume", nr), ("n_tok_jd", nj), ("n_tok_pair", npair)):
        p = np.percentile(a, qs)
        lenrep[nm] = {f"p{q}": float(v) for q, v in zip(qs, p)} | {"max": int(a.max()), "mean": float(a.mean())}
        print(f"  {nm:14s} p50={p[0]:6.0f} p90={p[1]:6.0f} p95={p[2]:6.0f} "
              f"p99={p[3]:6.0f} p99.9={p[4]:6.0f} max={a.max():6d}")
    p99pair = np.percentile(npair, 99)
    MAX_LEN = min(cfg["length_audit"]["max_len_cap"], int(2 ** np.ceil(np.log2(max(1, p99pair)))))
    over = float((npair > MAX_LEN).mean())
    print(f"\n  MAX_LEN = min(8192, next_pow2(p99={p99pair:.0f})) = {MAX_LEN}")
    print(f"  fraction of pairs exceeding MAX_LEN: {100*over:.3f}%")
    if over < 0.01:
        print("  -> under 1%: 'no truncation' is effectively true at this cap.")
    lenrep["MAX_LEN"] = MAX_LEN
    lenrep["frac_over_MAX_LEN"] = over
    lenrep["p90_vs_p99_note"] = {"p90_pair": float(np.percentile(npair, 90)), "p99_pair": float(p99pair)}
    rep["length_audit"] = lenrep

    # =============================================== 5. dedup + split
    print("\n" + "=" * 70, "\n5. DEDUP + SPLIT\n", "=" * 70, flush=True)
    keys = pq.read_table(stage, columns=["pair_id", "resume_key", "jd_key",
                                         "resume_id", "jd_id"] + T + ["weighted_score"]).to_pandas()
    print(f"staged rows: {len(keys):,}")

    grp = keys.groupby(["resume_key", "jd_key"], sort=False)
    sizes = grp.size()
    dupgroups = sizes[sizes > 1]
    print(f"(resume_key, jd_key) groups: {len(sizes):,} | groups with >1 row: {len(dupgroups):,} "
          f"| rows in them: {int(dupgroups.sum()):,}")

    noise = {}
    if len(dupgroups) > 0:
        dk = set(dupgroups.index)
        mask = pd.MultiIndex.from_arrays([keys.resume_key, keys.jd_key]).isin(dk)
        dd = keys[mask]
        for t in T:
            g = dd.groupby(["resume_key", "jd_key"])[t]
            # mean pairwise |difference| within a group, computed from the
            # group's mean absolute deviation (exact for n=2, close for n>2)
            mad = g.apply(lambda s: np.nanmean(np.abs(s - np.nanmean(s))) if s.notna().sum() > 1 else np.nan)
            noise[t] = float(np.nanmean(mad)) * 2.0
        print("\n  *** LABEL NOISE FLOOR (judge vs itself on repeated pairs) ***")
        for t in T:
            print(f"    {t:24s} mean pairwise |disagreement| = {noise[t]:.4f}")
        print("    A dev MAE at or below these numbers means you are fitting judge noise.")
    rep["duplicates"] = {"pair_id_dupes_X": x_dup, "pair_id_dupes_Y": y_dup,
                         "content_pair_groups": int(len(sizes)),
                         "content_pair_groups_gt1": int(len(dupgroups)),
                         "rows_in_dupe_groups": int(dupgroups.sum()) if len(dupgroups) else 0,
                         "label_noise_floor_mae": noise}

    # collapse duplicates: mean labels, first pair_id
    agg = {t: "mean" for t in T}
    agg["weighted_score"] = "mean"
    agg["pair_id"] = "first"
    agg["resume_id"] = "first"
    agg["jd_id"] = "first"
    dedup = keys.groupby(["resume_key", "jd_key"], sort=False).agg(agg).reset_index()
    print(f"\nafter collapsing content duplicates: {len(dedup):,} rows "
          f"({len(keys)-len(dedup):,} removed)")
    rep["counts"]["after_dedup"] = int(len(dedup))

    # Rows where the judge returned ok=false have all four targets null. They
    # contribute to no head and would only cost encoder time in Phase 2.
    allnull = dedup[T].isna().all(axis=1)
    n_allnull = int(allnull.sum())
    dedup = dedup[~allnull].reset_index(drop=True)
    print(f"dropped rows with all 4 targets null (judge ok=false): {n_allnull:,} "
          f"-> {len(dedup):,} rows")
    rep["counts"]["dropped_all_targets_null"] = n_allnull
    rep["counts"]["after_null_drop"] = int(len(dedup))

    # ---- grouping unit: native ids (spec 1), hashes kept as cross-check ----
    use_native = cfg["grouping"]["use_native_ids"]
    dedup["r_group"] = dedup["resume_id"] if use_native else dedup["resume_key"]
    dedup["j_group"] = dedup["jd_id"] if use_native else dedup["jd_key"]

    cuts = tuple(cfg["split"]["cuts"])
    mode = cfg["split"].get("mode", "resume_cold")
    ru = {k: assign(k, cfg["split"]["salt_resume"], cuts) for k in dedup.r_group.unique()}
    ju = {k: assign(k, cfg["split"]["salt_jd"], cuts) for k in dedup.j_group.unique()}
    dedup["r_split"] = dedup.r_group.map(ru)
    dedup["j_split"] = dedup.j_group.map(ju)
    hold_frac = float(cfg["split"].get("jd_holdout_frac", 0.0))
    jd_hold = {k for k in dedup.j_group.unique()
               if bucket(k, cfg["split"].get("salt_holdout", "holdout-v1")) < hold_frac}
    dedup["jd_held"] = dedup.j_group.isin(jd_hold)

    if mode == "double_cold":
        dedup["split"] = np.where(dedup.r_split == dedup.j_split, dedup.r_split, "discard")
        dedup["strict_eval"] = dedup.split.isin(("val", "test"))
    else:
        # resume_cold: group on the resume only. Every JD associated with a
        # resume follows that resume into its bucket -- nothing is discarded.
        # The JD holdout is removed from TRAIN only, so val/test pairs using a
        # held-out JD are genuinely both-unseen and give a leakage estimate.
        dedup["split"] = np.where(dedup.r_split == "train",
                                  np.where(dedup.jd_held, "discard", "train"),
                                  dedup.r_split)
        dedup["strict_eval"] = dedup.split.isin(("val", "test")) & dedup.jd_held

    vc = dedup.split.value_counts().to_dict()
    print(f"\n=== split (mode={mode}, resume cuts={cuts}, jd_holdout={hold_frac:.0%}) ===")
    for s in ("train", "val", "test", "discard"):
        n = int(vc.get(s, 0))
        print(f"  {s:8s} {n:>9,}  ({100*n/len(dedup):5.2f}% of pairs)"
              + ("   <- JDs held out of train only" if s == "discard" and mode != "double_cold" else ""))
    for s in ("val", "test"):
        ns = int((dedup.strict_eval & (dedup.split == s)).sum())
        print(f"  {s}[strict] {ns:>6,}  (both resume AND jd unseen)")
    rep["split_sizes"] = {s: int(vc.get(s, 0)) for s in ("train", "val", "test", "discard")}
    rep["split_mode"] = mode
    rep["strict_eval_sizes"] = {s: int((dedup.strict_eval & (dedup.split == s)).sum())
                                for s in ("val", "test")}
    rep["jd_holdout"] = {"frac": hold_frac, "n_jds_held": len(jd_hold)}
    rep["split_key_counts"] = {
        "resume_groups": {s: int(sum(1 for v in ru.values() if v == s)) for s in ("train", "val", "test")},
        "jd_groups_partition_unused_in_resume_cold": {
            s: int(sum(1 for v in ju.values() if v == s)) for s in ("train", "val", "test")}}

    # how much do JDs actually recur across splits? this is the thing the
    # resume-cold design trades away, so measure it rather than assert it.
    jt = set(dedup.loc[dedup.split == "train", "j_group"])
    jv = set(dedup.loc[dedup.split == "val", "j_group"])
    je = set(dedup.loc[dedup.split == "test", "j_group"])
    rep["jd_recurrence"] = {
        "jds_in_train": len(jt), "jds_in_val": len(jv), "jds_in_test": len(je),
        "val_jds_also_in_train": len(jv & jt),
        "pct_val_jds_seen_in_train": float(100 * len(jv & jt) / max(1, len(jv))),
        "test_jds_also_in_train": len(je & jt),
        "pct_test_jds_seen_in_train": float(100 * len(je & jt) / max(1, len(je)))}
    print(f"\n  JD recurrence across splits (the cost of resume-cold):")
    print(f"    {len(jv & jt):,}/{len(jv):,} val JDs seen in train "
          f"({100*len(jv&jt)/max(1,len(jv)):.1f}%)  -- use the [strict] subsets to quantify its effect")

    # ---- 4.3 diagnostics: JD-cold and random ----
    jd_only = {k: assign(k, "jdcold-v1", (0.80, 0.90)) for k in dedup.j_group.unique()}
    jdcold = dedup.j_group.map(jd_only).value_counts().to_dict()
    rng = np.random.default_rng(cfg["seed"])
    u = rng.random(len(dedup))
    randsizes = {"train": int((u < 0.8).sum()), "val": int(((u >= 0.8) & (u < 0.9)).sum()),
                 "test": int((u >= 0.9).sum())}
    print("\n=== diagnostic splits (sizes only, no files) ===")
    print(f"  JD-cold  (group on jd only, 80/10/10, keeps 100% of pairs): "
          f"{ {k:int(v) for k,v in jdcold.items()} }")
    print(f"  random on pair_id 80/10/10 (leakage yardstick):            {randsizes}")
    rep["diagnostic_splits"] = {"jd_cold": {k: int(v) for k, v in jdcold.items()},
                                "random_pair_id": randsizes}

    # =============================================== 6. label checks (spec 5)
    print("\n" + "=" * 70, "\n6. LABEL CHECKS\n", "=" * 70, flush=True)
    lab = rep["labels"] = {}
    n_clipped = 0
    for t in T:
        a = dedup[t].to_numpy()
        fin = np.isfinite(a)
        out_of_range = int(((a < 1) | (a > 5))[fin].sum())
        n_clipped += out_of_range
        hist = {int(b): int(((np.rint(a[fin]) == b)).sum()) for b in range(1, 6)}
        lab[t] = {"n": int(fin.sum()), "n_missing": int((~fin).sum()),
                  "pct_missing": float(100 * (~fin).mean()),
                  "min": float(np.nanmin(a)), "max": float(np.nanmax(a)),
                  "mean": float(np.nanmean(a)), "std": float(np.nanstd(a)),
                  "outside_1_5": out_of_range, "hist_rounded": hist}
        print(f"{t:24s} n={fin.sum():>8,} missing={(~fin).sum():>8,} "
              f"({100*(~fin).mean():5.2f}%) mean={np.nanmean(a):.4f} std={np.nanstd(a):.4f} "
              f"min={np.nanmin(a):.2f} max={np.nanmax(a):.2f} outside[1,5]={out_of_range}")
        print(f"{'':24s} hist(rounded) {hist}")
    print(f"\ntotal values clipped into [1,5]: {n_clipped}")
    rep["labels_clipped"] = n_clipped

    from scipy.stats import spearmanr
    print("\n=== 4x4 Spearman between aspects (pairwise-complete) ===")
    S = np.eye(4)
    for i in range(4):
        for j in range(i + 1, 4):
            m = dedup[T[i]].notna() & dedup[T[j]].notna()
            S[i, j] = S[j, i] = spearmanr(dedup.loc[m, T[i]], dedup.loc[m, T[j]]).statistic
    print(f"{'':24s}" + "".join(f"{t[:12]:>14s}" for t in T))
    for i, t in enumerate(T):
        print(f"{t:24s}" + "".join(f"{S[i,j]:>14.4f}" for j in range(4)))
    off = max(abs(S[i, j]) for i in range(4) for j in range(4) if i != j)
    print(f"max off-diagonal |rho| = {off:.4f} -> "
          f"{'REDUNDANT (>0.95)' if off > 0.95 else 'distinct enough for separate heads'}")
    rep["spearman_matrix"] = S.tolist()
    rep["spearman_max_offdiag"] = float(off)

    print("\n=== weighted_score ~ 4 sub-scores (OLS) ===")
    cm = dedup[T + ["weighted_score"]].dropna()
    A = np.column_stack([cm[T].to_numpy(), np.ones(len(cm))])
    beta, *_ = np.linalg.lstsq(A, cm.weighted_score.to_numpy(), rcond=None)
    pred = A @ beta
    r2 = 1 - ((cm.weighted_score - pred) ** 2).sum() / ((cm.weighted_score - cm.weighted_score.mean()) ** 2).sum()
    print(f"complete rows: {len(cm):,}")
    for t, b in zip(T, beta[:4]):
        print(f"  {t:24s} {b:+.6f}")
    print(f"  {'intercept':24s} {beta[4]:+.6f}")
    print(f"  R^2 = {r2:.6f} -> " + ("recompute the 5th score from the 4 predictions, do not predict it"
                                     if r2 > 0.99 else "NOT a clean linear function"))
    rep["weighted_score_ols"] = {"n": int(len(cm)), "coef": dict(zip(T, beta[:4].tolist())),
                                 "intercept": float(beta[4]), "r2": float(r2),
                                 "recommend_recompute": bool(r2 > 0.99)}

    print("\n=== split balance (per-aspect mean +- std) ===")
    bal = {}
    print(f"{'aspect':24s}" + "".join(f"{s:>20s}" for s in ("train", "val", "test")))
    for t in T:
        row, vals = "", {}
        for s in ("train", "val", "test"):
            a = dedup.loc[dedup.split == s, t]
            vals[s] = {"mean": float(a.mean()), "std": float(a.std()), "n": int(a.notna().sum())}
            row += f"{a.mean():>12.4f}+-{a.std():<6.3f}"
        bal[t] = vals
        d_val = abs(vals["val"]["mean"] - vals["train"]["mean"])
        d_test = abs(vals["test"]["mean"] - vals["train"]["mean"])
        flag = "  <-- DRIFT >0.15" if max(d_val, d_test) > 0.15 else ""
        print(f"{t:24s}{row}{flag}")
    rep["split_balance"] = bal

    # =============================================== 7. assertions (spec 4.4)
    print("\n" + "=" * 70, "\n7. ASSERTIONS\n", "=" * 70, flush=True)
    kept_df = dedup[dedup.split != "discard"]
    parts = {s: kept_df[kept_df.split == s] for s in ("train", "val", "test")}
    checks = []

    def chk(name, cond):
        checks.append({"check": name, "passed": bool(cond)})
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}")
        return cond

    ok = True
    for a in ("train", "val", "test"):
        for b in ("train", "val", "test"):
            if a < b:
                ok &= chk(f"pair_id disjoint {a}/{b}",
                          not set(parts[a].pair_id) & set(parts[b].pair_id))
                ok &= chk(f"resume_key disjoint {a}/{b}",
                          not set(parts[a].resume_key) & set(parts[b].resume_key))
    if mode == "double_cold":
        for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
            ok &= chk(f"jd_key disjoint {a}/{b}",
                      not set(parts[a].jd_key) & set(parts[b].jd_key))
    else:
        # Under resume_cold, JDs recur across splits BY DESIGN, so a global
        # jd disjointness assertion would be wrong. What must hold is that the
        # strict subsets use JDs the training set never saw.
        train_jd = set(parts["train"].jd_key)
        for s in ("val", "test"):
            st = parts[s][parts[s].strict_eval]
            ok &= chk(f"{s}[strict] jd_key never seen in train",
                      not set(st.jd_key) & train_jd)
            ok &= chk(f"len({s}[strict])={len(st):,} > 3000", len(st) > 3000)
    vals = kept_df[T].to_numpy()
    fin = np.isfinite(vals)
    ok &= chk("all non-null targets within [1,5]",
              bool(((vals[fin] >= 1) & (vals[fin] <= 5)).all()))
    ok &= chk("no row has all 4 targets null", bool(fin.any(axis=1).all()))
    ok &= chk(f"len(val)={len(parts['val']):,} > 3000", len(parts["val"]) > 3000)
    ok &= chk(f"len(test)={len(parts['test']):,} > 3000", len(parts["test"]) > 3000)
    rep["assertions"] = checks
    rep["assertions_all_passed"] = bool(ok)
    if not ok:
        print("\n!!! An assertion failed. Not writing split files. Investigate; do NOT "
              "drop the offending rows to make it pass.")
        json.dump(rep, open(os.path.join(OUT, "report.json"), "w"), indent=2, default=str)
        sys.exit(1)

    # =============================================== 8. write splits
    print("\n" + "=" * 70, "\n8. WRITING SPLITS\n", "=" * 70, flush=True)
    keep_pid = dict(zip(kept_df.pair_id, kept_df.split))
    strict_pid = dict(zip(kept_df.pair_id, kept_df.strict_eval))
    # collapsed label values, keyed by the surviving pair_id
    lab_by_pid = kept_df.set_index("pair_id")[T + ["weighted_score"]].to_dict("index")

    writers = {s: pq.ParquetWriter(os.path.join(OUT, f"{s}.parquet"), SCHEMA, compression="zstd")
               for s in ("train", "val", "test")}
    buf = {s: [] for s in writers}
    written = {s: 0 for s in writers}
    pf = pq.ParquetFile(stage)
    for bi in range(pf.num_row_groups):
        tb = pf.read_row_group(bi).to_pylist()
        for r in tb:
            s = keep_pid.get(r["pair_id"])
            if s is None:
                continue
            lv = lab_by_pid[r["pair_id"]]
            for t in T:
                v = lv[t]
                r[t] = None if v is None or (isinstance(v, float) and np.isnan(v)) else float(np.clip(v, 1, 5))
            ws = lv["weighted_score"]
            r["weighted_score"] = None if ws is None or (isinstance(ws, float) and np.isnan(ws)) else float(ws)
            nt = ntok.get(r["pair_id"])
            if nt:
                r["n_tok_resume"], r["n_tok_jd"], r["n_tok_pair"] = nt
            r["strict_eval"] = bool(strict_pid.get(r["pair_id"], False))
            buf[s].append(r)
            written[s] += 1
            if len(buf[s]) >= CH:
                writers[s].write_table(pa.Table.from_pylist(buf[s], schema=SCHEMA)); buf[s] = []
    for s, w in writers.items():
        if buf[s]:
            w.write_table(pa.Table.from_pylist(buf[s], schema=SCHEMA))
        w.close()
        print(f"  {s}.parquet: {written[s]:,} rows "
              f"({os.path.getsize(os.path.join(OUT, f'{s}.parquet'))/1e6:.1f} MB)")
    rep["rows_written"] = written

    manifest = {"salts": {"resume": cfg["split"]["salt_resume"], "jd": cfg["split"]["salt_jd"]},
                "cuts": list(cuts), "grouping_unit": "native_id" if use_native else "sha1_key",
                "resume_group_split": ru, "jd_group_split": ju}
    json.dump(manifest, open(os.path.join(OUT, "split_manifest.json"), "w"))
    print(f"  split_manifest.json ({len(ru):,} resume groups, {len(ju):,} jd groups)")

    os.remove(stage)
    rep["elapsed_s"] = round(time.time() - t0, 1)
    json.dump(rep, open(os.path.join(OUT, "report.json"), "w"), indent=2, default=str)
    write_report_md(rep, os.path.join(OUT, "report.md"), T)
    print(f"\nDONE in {rep['elapsed_s']/60:.1f} min -> {OUT}")


def write_report_md(rep, path, T):
    L = []
    a = L.append
    a("# Phase 1 — Data Preparation Report\n")
    a(f"Elapsed: {rep['elapsed_s']/60:.1f} min\n")

    a("## 1. Confirmed JSON field paths\n")
    a("| config key | JSON path | present |\n|---|---|---|")
    for k, v in rep["field_paths"].items():
        a(f"| `{k}` | `{v['path']}` | {v['present']} |")
    a("")

    c = rep["counts"]
    a("## 2. Record counts\n")
    a("| stage | rows |\n|---|---|")
    for k, lbl in [("x_lines", "X lines"), ("y_lines", "y lines"),
                   ("x_duplicate_pair_id", "duplicate pair_id in X (dropped)"),
                   ("y_duplicate_pair_id", "duplicate pair_id in y (dropped)"),
                   ("y_ok_false", "y rows with ok=false"),
                   ("inner_join", "inner join on pair_id"),
                   ("x_unlabelled_dropped", "X rows with no label (dropped)"),
                   ("after_dedup", "after collapsing content duplicates")]:
        if k in c:
            a(f"| {lbl} | {c[k]:,} |")
    a("")

    d = rep["duplicates"]
    a("## 3. Duplicates and the label-noise floor\n")
    a(f"- `(resume_key, jd_key)` groups: **{d['content_pair_groups']:,}**")
    a(f"- groups seen more than once: **{d['content_pair_groups_gt1']:,}** "
      f"({d['rows_in_dupe_groups']:,} rows), collapsed to the mean label\n")
    if d["label_noise_floor_mae"]:
        a("**Label-noise floor** — the judge's mean pairwise disagreement with itself "
          "on the same pair. No model can beat this; a dev MAE at or below it means "
          "you are fitting noise.\n")
        a("| aspect | mean pairwise abs disagreement |\n|---|---|")
        for k, v in d["label_noise_floor_mae"].items():
            a(f"| {k} | {v:.4f} |")
    else:
        a("_No repeated (resume, jd) content pairs, so no direct noise-floor estimate._")
    a("")

    cl = rep["cleaning"]
    a("## 4. Cleaning impact\n")
    a(f"Sample n={cl['sample_n']}, mean char reduction **{cl['mean_char_reduction_pct']:.2f}%** "
      f"({cl['chars_before_mean']:.0f} → {cl['chars_after_mean']:.0f} chars/pair). "
      "Text is kept **cased**; lowercasing is used for dedup keys only.\n")
    b = rep["boilerplate"]
    a(f"Boilerplate (measured, **not applied**): {b['jds_with_match']:,}/{b['jds_scanned']:,} JDs "
      f"({b['pct_jds_with_match']:.2f}%) match; would remove {b['chars_that_would_be_removed']:,} chars.\n")
    a("<details><summary>5 before/after examples</summary>\n")
    for ex in cl["examples"]:
        a(f"\n**{ex['pair_id']}**\n")
        for f in ("resume", "jd"):
            a(f"_{f} before:_\n```\n{ex[f+'_before']}\n```")
            a(f"_{f} after:_\n```\n{ex[f+'_after']}\n```")
    a("\n</details>\n")

    la = rep["length_audit"]
    a("## 5. Length audit\n")
    a("| field | p50 | p90 | p95 | p99 | p99.9 | max |\n|---|---|---|---|---|---|---|")
    for nm in ("n_tok_resume", "n_tok_jd", "n_tok_pair"):
        v = la[nm]
        a(f"| {nm} | {v['p50']:.0f} | {v['p90']:.0f} | {v['p95']:.0f} | "
          f"{v['p99']:.0f} | {v['p99.9']:.0f} | {v['max']:,} |")
    a(f"\n**MAX_LEN = {la['MAX_LEN']}**, exceeded by {100*la['frac_over_MAX_LEN']:.3f}% of pairs.")
    if la["frac_over_MAX_LEN"] < 0.01:
        a("Under 1%, so \"no truncation\" is effectively true at this cap.")
    a(f"\n`n_tok_*` columns are populated for the {rep['config']['length_audit']['sample_size']:,}-pair "
      "audit sample only and are null elsewhere; Phase 2 recomputes them for all rows.\n")

    a("## 6. Label statistics\n")
    a("| aspect | n | missing | mean | std | min | max | outside [1,5] |\n|---|---|---|---|---|---|---|---|")
    for t in T:
        v = rep["labels"][t]
        a(f"| {t} | {v['n']:,} | {v['n_missing']:,} ({v['pct_missing']:.2f}%) | {v['mean']:.4f} | "
          f"{v['std']:.4f} | {v['min']:.2f} | {v['max']:.2f} | {v['outside_1_5']} |")
    a("\n| aspect | 1 | 2 | 3 | 4 | 5 |\n|---|---|---|---|---|---|")
    for t in T:
        h = rep["labels"][t]["hist_rounded"]
        a(f"| {t} | " + " | ".join(f"{h[str(b)] if str(b) in h else h.get(b,0):,}" for b in range(1, 6)) + " |")
    a("")

    a("### 4×4 Spearman between aspects\n")
    a("| | " + " | ".join(T) + " |\n|---|" + "---|" * 4)
    for i, t in enumerate(T):
        a(f"| **{t}** | " + " | ".join(f"{rep['spearman_matrix'][i][j]:.4f}" for j in range(4)) + " |")
    a(f"\nMax off-diagonal |ρ| = **{rep['spearman_max_offdiag']:.4f}** — "
      + ("above 0.95, heads are largely redundant."
         if rep["spearman_max_offdiag"] > 0.95 else "below 0.95, aspects are distinct enough for separate heads.")
      + " No architecture change in this phase.\n")

    o = rep["weighted_score_ols"]
    a("### `weighted_score` as a linear function of the 4 sub-scores\n")
    a(f"n={o['n']:,}, **R² = {o['r2']:.6f}**\n")
    a("| term | coefficient |\n|---|---|")
    for k, v in o["coef"].items():
        a(f"| {k} | {v:+.6f} |")
    a(f"| intercept | {o['intercept']:+.6f} |")
    a(f"\n{'R² > 0.99 — recompute the weighted score from the 4 predictions rather than predicting it.' if o['recommend_recompute'] else 'R² ≤ 0.99 — not a clean linear function; the recovered weights above are approximate.'}\n")

    a("### Split balance\n")
    a("| aspect | train | val | test |\n|---|---|---|---|")
    for t in T:
        v = rep["split_balance"][t]
        a(f"| {t} | {v['train']['mean']:.3f} ± {v['train']['std']:.3f} | "
          f"{v['val']['mean']:.3f} ± {v['val']['std']:.3f} | "
          f"{v['test']['mean']:.3f} ± {v['test']['std']:.3f} |")
    a("")

    s = rep["split_sizes"]
    tot = sum(s.values())
    mode = rep.get("split_mode", "resume_cold")
    a("## 7. Splits\n")
    if mode == "double_cold":
        a("Double-cold: both axes partitioned; a pair is kept only if its resume side and "
          "its JD side land in the *same* split, otherwise discarded.\n")
    else:
        a("**Resume-cold.** Grouping is on `resume_id` only: every JD associated with a "
          "resume follows that resume into its bucket, so **nothing is discarded for "
          "splitting purposes**. JD reuse *within* a bucket is deliberate and useful — it "
          "gives the model many contrasting JDs per resume.\n")
        a(f"The `discard` row below is not split loss: it is the **{rep['jd_holdout']['frac']:.0%} "
          f"JD holdout** ({rep['jd_holdout']['n_jds_held']:,} JDs) removed from *train only*, so "
          "that val/test pairs using those JDs are genuinely unseen on both axes.\n")
    a("| split | pairs | % of pairs |\n|---|---|---|")
    for k in ("train", "val", "test", "discard"):
        lbl = "JD holdout (removed from train)" if k == "discard" and mode != "double_cold" else k
        a(f"| {lbl} | {s[k]:,} | {100*s[k]/tot:.2f}% |")
    if mode != "double_cold":
        se = rep["strict_eval_sizes"]
        a(f"\n### The two evaluation numbers you get\n")
        a("| eval set | pairs | JD seen in train? | what it tells you |\n|---|---|---|---|")
        a(f"| val (all) | {s['val']:,} | yes | primary metric, high precision |")
        a(f"| val [strict] | {se['val']:,} | **no** | both-unseen generalisation |")
        a(f"| test (all) | {s['test']:,} | yes | |")
        a(f"| test [strict] | {se['test']:,} | **no** | |")
        jr = rep["jd_recurrence"]
        a(f"\n**The gap between `val (all)` and `val [strict]` is the JD-leakage estimate.** "
          f"{jr['pct_val_jds_seen_in_train']:.1f}% of val JDs appear somewhere in train, which is "
          "expected and by design; the strict subset is what tells you whether that inflates the "
          "score. Rows carry a `strict_eval` boolean so both numbers come from one file.\n")
    a(f"\nGroup counts: {rep['split_key_counts']}\n")
    a("### Diagnostic splits (sizes only)\n")
    a(f"- **JD-cold** (group on jd only, keeps 100% of pairs): `{rep['diagnostic_splits']['jd_cold']}`")
    a("  Use this split instead if the deployment case is \"new JD against an existing "
      "resume pool\". The cold-start split above is the right one if both sides can be unseen.")
    a(f"- **Random on pair_id** (leakage yardstick only): `{rep['diagnostic_splits']['random_pair_id']}`\n")
    a(f"Native-id vs content-hash mismatches: `{rep['id_vs_hash_mismatch']}` "
      "(a native id mapping to more than one distinct cleaned text).\n")

    a("## 8. Assertions\n")
    a("| check | result |\n|---|---|")
    for ch in rep["assertions"]:
        a(f"| {ch['check']} | {'PASS' if ch['passed'] else 'FAIL'} |")
    a(f"\nAll passed: **{rep['assertions_all_passed']}**\n")

    a("## 9. Known residual risks\n")
    a("- **Near-duplicate resumes/JDs** (same document with minor edits) do not collapse "
      "under an exact hash and will still leak across splits. Out of scope for Phase 1; "
      "revisit if Phase 3 metrics look too good.\n")
    open(path, "w").write("\n".join(L))


if __name__ == "__main__":
    main()
