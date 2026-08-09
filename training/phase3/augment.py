#!/usr/bin/env python3
"""Phase 3 sec 2 -- offline augmentation of the TRAIN split only.

Both transforms are label-preserving. Labels came from specific text, so
anything that changes meaning (dropping bullets, swapping synonyms) would
invalidate the score attached to it. Whitespace and casing change no meaning.

Writes:
  train_aug.parquet   deliverable, 2x train, with an is_aug column
  train_aug.arrow     same rows, uncompressed Feather, for memory-mapped loading
"""
import argparse, json, os, random, time
import pyarrow as pa
import pyarrow.parquet as pq


def newline_noise(text, rng, p_break=0.03, p_dup=0.15):
    out = []
    for tok in text.split(" "):
        out.append(tok)
        r = rng.random()
        if r < p_break:
            out.append(rng.choice(["\n", "\r\n", "\r", "\n\n", "\t"]))
        elif r < p_break + 0.02:
            out.append("  ")
    t = " ".join(out)
    t = t.replace("\n", "\n\n") if rng.random() < p_dup else t
    return t


def case_noise(text, rng):
    r = rng.random()
    if r < 0.45:
        return text.lower()
    if r < 0.55:
        return text.upper()
    if r < 0.85:
        return " ".join(w.lower() if rng.random() < 0.5 else w for w in text.split(" "))
    return text


def augment(text, rng):
    return newline_noise(case_noise(text, rng), rng)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.json"))
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    cfg = json.load(open(args.config))
    d = cfg["data_dir"]
    t0 = time.time()

    src = os.path.join(d, "train.parquet")
    pf = pq.ParquetFile(src)
    n_in = pf.metadata.num_rows if not args.limit else min(args.limit, pf.metadata.num_rows)
    print(f"train rows: {n_in:,}  -> writing {2*n_in:,} (1 augmented copy each)")

    schema = pf.schema_arrow.append(pa.field("is_aug", pa.bool_()))
    pp = os.path.join(d, "train_aug.parquet")
    ap_ = os.path.join(d, "train_aug.arrow")
    rng = random.Random(cfg["seed"])
    samples = []
    done = 0

    # Streamed in chunks: materialising all 663k texts as Python lists twice
    # would peak past this box's RAM. Peak here is one chunk.
    pw = pq.ParquetWriter(pp, schema, compression="zstd")
    sink = pa.OSFile(ap_, "wb")
    aw = pa.ipc.new_file(sink, schema)
    try:
        for batch in pf.iter_batches(batch_size=20000):
            if args.limit and done >= args.limit:
                break
            t = pa.Table.from_batches([batch])
            if args.limit and done + t.num_rows > args.limit:
                t = t.slice(0, args.limit - done)
            n = t.num_rows
            res = t.column("resume_text").to_pylist()
            jds = t.column("jd_text").to_pylist()
            # applied independently per field: a real pipeline breaks one
            # document without breaking the other
            aug_res = [augment(x, rng) for x in res]
            aug_jd = [augment(x, rng) for x in jds]
            if not samples:
                samples = [(res[0], aug_res[0]), (res[1], aug_res[1])]

            orig = t.append_column("is_aug", pa.array([False] * n, pa.bool_()))
            arrays = []
            for c in t.column_names:
                if c == "resume_text":
                    arrays.append(pa.chunked_array([pa.array(aug_res, pa.string())]))
                elif c == "jd_text":
                    arrays.append(pa.chunked_array([pa.array(aug_jd, pa.string())]))
                else:
                    # pair_id / resume_key / jd_key / labels copied unchanged, so
                    # an augmented row cannot cross the Phase 1 split boundary
                    arrays.append(t.column(c))
            aug = pa.Table.from_arrays(
                arrays + [pa.chunked_array([pa.array([True] * n, pa.bool_())])],
                schema=schema)

            for tab in (orig, aug):
                pw.write_table(tab)
                aw.write_table(tab)
            done += n
            print(f"  {done:,}/{n_in:,} rows  ({time.time()-t0:.0f}s)", flush=True)
    finally:
        pw.close(); aw.close(); sink.close()

    print(f"\nwrote {pp} ({os.path.getsize(pp)/1e9:.2f} GB)")
    print(f"wrote {ap_} ({os.path.getsize(ap_)/1e9:.2f} GB, memory-mappable)")
    print("\n--- sample augmentation ---")
    for before, after in samples:
        print(f"\nBEFORE: {before[:200]!r}")
        print(f"AFTER : {after[:200]!r}")
    print(f"\ndone in {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
