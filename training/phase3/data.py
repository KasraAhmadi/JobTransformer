"""Dataset, on-the-fly tokenizing collator, and length-bucketed batching."""
import os
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.feather as feather
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset, Sampler


def load_table(path):
    """Feather is memory-mapped (zero RAM for the text); parquet is read in."""
    if path.endswith(".arrow"):
        return pa.ipc.open_file(pa.memory_map(path, "rb")).read_all()
    return pq.read_table(path)


class PairTable(Dataset):
    """`indices` selects a subset while keeping .y/.approx/.missing aligned, so
    every code path (smoke, eval subsets, full runs) is the same code path."""

    def __init__(self, path, aspects, missing_policy="impute_3.0", indices=None):
        self.t = load_table(path)
        self.aspects = aspects
        self.res = self.t.column("resume_text")
        self.jd = self.t.column("jd_text")
        y = np.stack([self.t.column(a).to_numpy(zero_copy_only=False).astype(np.float32)
                      for a in aspects], axis=1)
        missing = ~np.isfinite(y)
        if missing_policy == "impute_3.0":
            y = np.where(missing, 3.0, y)
        else:                       # 'mask' -> keep NaN, loss ignores it
            y = np.where(missing, np.nan, y)
        # char length drives bucketing; from Arrow offsets, no text read
        approx = ((pc.binary_length(self.res).to_numpy(zero_copy_only=False)
                   + pc.binary_length(self.jd).to_numpy(zero_copy_only=False)) // 4)

        self.idx = np.arange(self.t.num_rows) if indices is None else np.asarray(indices)
        self.y = y[self.idx]
        self.missing = missing[self.idx]
        self.approx = approx[self.idx]
        self.missing_counts = self.missing.sum(0)

    def subset(self, indices):
        """View over this table's own rows, sharing the mmapped columns."""
        s = object.__new__(PairTable)
        s.t, s.aspects, s.res, s.jd = self.t, self.aspects, self.res, self.jd
        sel = np.asarray(indices)
        s.idx = self.idx[sel]
        s.y, s.missing, s.approx = self.y[sel], self.missing[sel], self.approx[sel]
        s.missing_counts = s.missing.sum(0)
        return s

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        r = int(self.idx[i])
        return {"resume_text": self.res[r].as_py(),
                "jd_text": self.jd[r].as_py(),
                "y": self.y[i]}


class Collator:
    def __init__(self, tok, max_len):
        self.tok, self.max_len = tok, max_len

    def __call__(self, rows):
        enc = self.tok([r["resume_text"] for r in rows],
                       [r["jd_text"] for r in rows],
                       truncation="longest_first", max_length=self.max_len,
                       padding=True, return_tensors="pt")
        y = torch.from_numpy(np.stack([r["y"] for r in rows]))
        return enc["input_ids"], enc["attention_mask"], y


class BucketSampler(Sampler):
    """Shuffle -> chunks of pool*bs -> sort each chunk by length -> cut into
    batches -> shuffle batch order. Keeps randomness, kills most padding."""

    def __init__(self, approx, batch_size, shuffle=True, seed=42, pool=50):
        self.approx, self.bs, self.shuffle, self.seed, self.pool = \
            approx, batch_size, shuffle, seed, pool
        self.epoch = 0

    def set_epoch(self, e):
        self.epoch = e

    def __iter__(self):
        n = len(self.approx)
        rng = np.random.default_rng(self.seed + self.epoch)
        order = rng.permutation(n) if self.shuffle else np.arange(n)
        batches = []
        step = self.pool * self.bs
        for s in range(0, n, step):
            chunk = order[s:s + step]
            chunk = chunk[np.argsort(self.approx[chunk], kind="stable")]
            for b in range(0, len(chunk), self.bs):
                batches.append(chunk[b:b + self.bs])
        if self.shuffle:
            rng.shuffle(batches)
        return iter([b.tolist() for b in batches])

    def __len__(self):
        return (len(self.approx) + self.bs - 1) // self.bs


def subset_indices(n, k, seed=42):
    if not k or k >= n:
        return np.arange(n)
    return np.sort(np.random.default_rng(seed).choice(n, k, replace=False))
