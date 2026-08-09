#!/usr/bin/env python3
"""Embed a pool (resumes.json / job_descriptions.json) into a vector index.

    .venv/bin/python embed_pool.py --pool resumes --batch-size 8
    .venv/bin/python embed_pool.py --pool job_descriptions --batch-size 8

Only the `text` field is embedded -- no ids, no source, no other metadata gets
into the vector. Ids are written alongside in the same row order so a vector can
always be traced back to its document.

Model: Alibaba-NLP/gte-modernbert-base, **CLS pooling** (confirmed from the
repo's 1_Pooling/config.json -- mean pooling silently produces worse vectors for
this model), L2-normalised so inner product == cosine.

Long documents are embedded without dropping text: each document is tokenized
once, split into model-maximum windows, every window is embedded, and the window
vectors are token-count-weighted into one normalized document vector.

Outputs, under index/:
    <pool>.vectors.npy   float32 [N, 768], L2-normalised, row-aligned with ids
    <pool>.ids.json      the document ids, in row order
    <pool>.faiss         IndexFlatIP -- exact cosine search over the pool
    <pool>.meta.json     model, dims, token stats, timing
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

# Data locations are shared across the pipeline; see paths.py.
from paths import DATA_STORE, INDEX_DIR  # noqa: E402

ROOT = DATA_STORE

MODEL_NAME = "Alibaba-NLP/gte-modernbert-base"
MODEL_DIMS = 768

def load_texts(path: Path) -> tuple[list[str], list[str]]:
    """Read a pool file, returning (ids, texts).

    build_pool.py writes one record per line inside a JSON array, so the file
    can be parsed line-wise -- which avoids materialising a second full copy of
    a 600 MB document the way json.load does. Falls back to a normal parse if
    the shape is ever anything else.
    """
    ids: list[str] = []
    texts: list[str] = []
    with path.open("r", encoding="utf-8") as fh:
        first = fh.readline().strip()
        if first != "[":
            fh.seek(0)
            for rec in json.load(fh):
                ids.append(rec["id"])
                texts.append(rec["text"])
            return ids, texts
        for line in fh:
            line = line.strip().rstrip(",")
            if not line or line == "]":
                continue
            rec = json.loads(line)
            ids.append(rec["id"])
            texts.append(rec["text"])
    return ids, texts

def model_max_len(tokenizer, model) -> int:
    """Return the real model context size, ignoring tokenizer sentinel values."""
    cfg_len = getattr(model.config, "max_position_embeddings", None)
    tok_len = getattr(tokenizer, "model_max_length", None)
    candidates = [
        int(v)
        for v in (cfg_len, tok_len)
        if isinstance(v, int) and 0 < v < 1_000_000
    ]
    if not candidates:
        raise ValueError("Could not determine a finite model max length")
    return min(candidates)

def special_token_count(tokenizer) -> int:
    return int(tokenizer.num_special_tokens_to_add(pair=False))

def add_single_sequence_special_tokens(tokenizer, token_ids: list[int]) -> list[int]:
    empty_ids = tokenizer("", add_special_tokens=True)["input_ids"]
    if len(empty_ids) == 0:
        return token_ids
    if len(empty_ids) == 1:
        return [empty_ids[0], *token_ids]
    if len(empty_ids) == 2:
        return [empty_ids[0], *token_ids, empty_ids[1]]
    prefix_len = len(empty_ids) // 2
    return [*empty_ids[:prefix_len], *token_ids, *empty_ids[prefix_len:]]

def embed_token_windows(
    *,
    token_ids: list[int],
    tokenizer,
    model,
    torch,
    device: str,
    max_len: int,
    batch_size: int,
) -> tuple[np.ndarray, int, int]:
    """Embed all token windows for one document and return a pooled vector."""
    body_len = max_len - special_token_count(tokenizer)
    if body_len <= 0:
        raise ValueError(f"max_len={max_len} leaves no room for document tokens")

    if token_ids:
        windows = [token_ids[i : i + body_len] for i in range(0, len(token_ids), body_len)]
    else:
        windows = [[]]

    chunk_vecs: list[np.ndarray] = []
    chunk_weights: list[int] = []
    for start in range(0, len(windows), batch_size):
        chunk_batch = windows[start : start + batch_size]
        input_ids = [
            add_single_sequence_special_tokens(tokenizer, chunk)
            for chunk in chunk_batch
        ]
        enc = tokenizer.pad(
            {"input_ids": input_ids},
            padding=True,
            return_attention_mask=True,
            return_tensors="pt",
        ).to(device)
        hidden = model(**enc).last_hidden_state
        vec = hidden[:, 0]
        vec = torch.nn.functional.normalize(vec, p=2, dim=1)
        chunk_vecs.append(vec.float().cpu().numpy())
        chunk_weights.extend(max(1, len(chunk)) for chunk in chunk_batch)

    chunks = np.vstack(chunk_vecs)
    weights = np.asarray(chunk_weights, dtype=np.float32)
    pooled = np.average(chunks, axis=0, weights=weights)
    pooled /= np.linalg.norm(pooled) + 1e-12
    return pooled.astype(np.float32), len(windows), len(token_ids)

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pool", required=True, choices=["resumes", "job_descriptions"])
    ap.add_argument(
        "--max-len",
        type=int,
        help="token window size; defaults to the model's true maximum",
    )
    ap.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="number of max-length chunks per GPU batch",
    )
    ap.add_argument("--limit", type=int, help="embed only the first N (for smoke tests)")
    args = ap.parse_args()

    import torch
    from transformers import AutoModel, AutoTokenizer

    src = ROOT / f"{args.pool}.json"
    print(f"[load] {src.name}")
    ids, texts = load_texts(src)
    if args.limit:
        ids, texts = ids[: args.limit], texts[: args.limit]
    n = len(texts)
    print(f"[load] {n:,} documents")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(
        MODEL_NAME, torch_dtype=torch.float16 if device == "cuda" else torch.float32
    ).to(device).eval()
    max_len = args.max_len or model_max_len(tok, model)
    true_max_len = model_max_len(tok, model)
    if max_len > true_max_len:
        raise ValueError(f"--max-len {max_len} exceeds model maximum {true_max_len}")
    print(f"[model] {MODEL_NAME} on {device} max_len={max_len} full_document_chunking=True")

    # Tokenization is done per document so long records can be split into as
    # many model-maximum windows as needed. Sorting by character length keeps
    # progress ETA less noisy: short documents finish first, long ones later.
    order = np.argsort([len(t) for t in texts])
    out = np.zeros((n, MODEL_DIMS), dtype=np.float32)
    doc_weights = np.zeros(n, dtype=np.float32)

    started = time.perf_counter()
    total_chunks = 0
    total_tokens = 0
    split_docs = 0
    max_doc_chunks = 0
    done = 0
    pending_ids: list[list[int]] = []
    pending_rows: list[int] = []
    pending_weights: list[int] = []

    def flush_pending() -> None:
        nonlocal pending_ids, pending_rows, pending_weights
        if not pending_ids:
            return
        enc = tok.pad(
            {"input_ids": pending_ids},
            padding=True,
            return_attention_mask=True,
            return_tensors="pt",
        ).to(device)
        hidden = model(**enc).last_hidden_state
        vec = hidden[:, 0]
        vec = torch.nn.functional.normalize(vec, p=2, dim=1)
        vec_np = vec.float().cpu().numpy()
        for row_i, weight_i, chunk_vec in zip(pending_rows, pending_weights, vec_np):
            out[row_i] += chunk_vec * float(weight_i)
            doc_weights[row_i] += float(weight_i)
        pending_ids = []
        pending_rows = []
        pending_weights = []

    with torch.inference_mode():
        for row in order:
            token_ids = tok.encode(texts[row], add_special_tokens=False)
            body_len = max_len - special_token_count(tok)
            if body_len <= 0:
                raise ValueError(f"max_len={max_len} leaves no room for document tokens")
            windows = (
                [token_ids[i : i + body_len] for i in range(0, len(token_ids), body_len)]
                if token_ids
                else [[]]
            )
            doc_chunks = len(windows)
            doc_tokens = len(token_ids)
            for chunk in windows:
                pending_ids.append(add_single_sequence_special_tokens(tok, chunk))
                pending_rows.append(int(row))
                pending_weights.append(max(1, len(chunk)))
                if len(pending_ids) >= args.batch_size:
                    flush_pending()

            total_chunks += doc_chunks
            total_tokens += doc_tokens
            split_docs += int(doc_chunks > 1)
            max_doc_chunks = max(max_doc_chunks, doc_chunks)

            done += 1
            if done == 1 or done % 5_000 == 0 or done == n:
                rate = done / (time.perf_counter() - started)
                eta = (n - done) / rate / 60
                chunk_rate = total_chunks / (time.perf_counter() - started)
                print(
                    f"  {done:>7,}/{n:,}  {rate:6.1f} doc/s  "
                    f"{chunk_rate:6.1f} chunks/s  eta {eta:5.1f} min",
                    flush=True,
                )
        flush_pending()

    missing = np.flatnonzero(doc_weights == 0)
    if missing.size:
        raise RuntimeError(f"{missing.size} documents were not embedded")
    out /= doc_weights[:, None]
    norms = np.linalg.norm(out, axis=1, keepdims=True) + 1e-12
    out /= norms

    elapsed = time.perf_counter() - started
    print(f"[embed] {n:,} in {elapsed/60:.1f} min ({n/elapsed:.1f} doc/s)")

    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    np.save(INDEX_DIR / f"{args.pool}.vectors.npy", out)
    (INDEX_DIR / f"{args.pool}.ids.json").write_text(json.dumps(ids), encoding="utf-8")

    # IndexFlatIP over L2-normalised vectors == exact cosine similarity. Flat
    # (not IVF/HNSW) is deliberate: at a few hundred thousand vectors an exact
    # scan is still fast, and it keeps recall at 1.0 so pair selection is never
    # distorted by an index approximation.
    import faiss

    index = faiss.IndexFlatIP(out.shape[1])
    index.add(out)
    faiss.write_index(index, str(INDEX_DIR / f"{args.pool}.faiss"))

    meta = {
        "pool": args.pool,
        "model": MODEL_NAME,
        "pooling": "cls",
        "normalized": True,
        "dims": int(out.shape[1]),
        "count": n,
        "max_len": max_len,
        "full_document_chunking": True,
        "truncated_docs": 0,
        "truncated_pct": 0.0,
        "total_tokens": int(total_tokens),
        "total_chunks": int(total_chunks),
        "mean_chunks_per_doc": round(total_chunks / n, 3),
        "split_docs": int(split_docs),
        "split_docs_pct": round(100 * split_docs / n, 2),
        "max_doc_chunks": int(max_doc_chunks),
        "embed_minutes": round(elapsed / 60, 2),
        "index": "faiss.IndexFlatIP (exact cosine)",
    }
    (INDEX_DIR / f"{args.pool}.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[write] index/{args.pool}.{{vectors.npy,ids.json,faiss,meta.json}}")
    print(
        f"[note] full-document chunking: {split_docs:,} docs "
        f"({meta['split_docs_pct']}%) needed >1 chunk; no content tokens were truncated"
    )
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
