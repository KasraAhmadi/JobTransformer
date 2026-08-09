"""GPU inference and span-level explanations for the phase-5 scorer.

The explanation signal is the trained per-aspect pooler attention, and nothing
else.  Gradient x activation and the attention*gradient hybrid were removed:
they cost a backward pass per head on every request (four extra passes, the
dominant term in the response time) and they never earned it -- the deletion
tests never separated them from attention, so the UI was paying latency for a
signal it could not justify.

Attention is accumulated over SPANS rather than reported per token.  With
entmax the Phase 5 poolers put mass on roughly 18-34 individual word-pieces
scattered through a document, and a reader has to rebuild the sentence around
each one to make sense of it.  Summing that mass over sentence-sized spans
(see ``segment.py`` for the splitting policy) gives a highlight that can be read
directly.  Two rankings are exposed:

* ``density`` -- mass / number of tokens.  THE DEFAULT.  Under an equal-budget
                 deletion test on 80 real held-out pairs it ranked first in 29
                 of 32 configuration x side cells, and was never significantly
                 beaten.  Six candidates were tried (see tuning/); the ordering
                 was density > sqrt > log > mass ~ max_token ~ top3_mean.
* ``mass``    -- total attention in the span, unnormalised.  Long spans win on
                 volume.  Kept because it answers a different question -- "where
                 did the attention go" rather than "which line is densest" --
                 but it is measurably the weaker highlight.

Attention still shows where the pooler looked, not what caused the score: the
Phase 5 faithfulness audit passes 1/8 aspect-segment pairs at the 2.0 bar.
"""
from __future__ import annotations

import json
import os
import sys
import threading
from bisect import bisect_right
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoTokenizer

from segment import (
    ORDERS,
    DEFAULT_JD_MIN_WORDS,
    DEFAULT_MERGE_BELOW_WORDS,
    DEFAULT_ORDER,
    DEFAULT_RESUME_MIN_WORDS,
    count_words,
    segment_spans,
)


ROOT = Path(__file__).resolve().parents[1]
# Phase 4: the Phase 3 pooler was degenerate -- tanh saturated on ModernBERT's
# unnormalised hidden states (token norm ~39), so every token produced an
# identical energy and the attention was EXACTLY uniform (entropy/logN = 1.0000).
# Phase 4 adds LayerNorm + across-token centring + entmax15 + an entropy penalty.
# Phase 5 = same architecture as Phase 4 (model.py is byte-identical), retrained
# with lambda_entropy 0.1 -> 0.04 and 3 epochs. Test MSE 0.5168 -> 0.4560, and the
# attention widened from ~3 to ~8 effective resume tokens.
# Phase 5's model.py/train.py/data.py were byte-identical to Phase 4's -- it is
# the same architecture retrained with different hyperparameters -- so only one
# copy of the code is kept, under training/phase4. training/phase5 holds the
# config and the run. CODE_DIR is where the class lives; RUN_DIR is the weights.
CODE_DIR = ROOT / "training" / "phase4"
RUN_DIR = Path(os.environ.get(
    "PLAYGROUND_RUN_DIR",
    str(ROOT / "training" / "phase5" / "runs" / "phase5_seed42"),
))
sys.path.insert(0, str(CODE_DIR))

from model import ResumeJDScorer  # noqa: E402


# `density` is the default: it won 29 of 32 config x side cells on 80 real test
# pairs under the equal-budget deletion test, and was never significantly worse
# anywhere. See tuning/REPORT.md.
STRATEGIES = ("density", "mass")
DEFAULT_STRATEGY = "density"
MAX_TOP_TOKENS = 4


class InferenceError(RuntimeError):
    """An actionable model/runtime error suitable for an API response."""


def _json_float(value: torch.Tensor | float, digits: int = 6) -> float:
    number = float(value.item() if isinstance(value, torch.Tensor) else value)
    return round(number, digits)


def _attention_stats(values: torch.Tensor, mask: torch.Tensor) -> dict[str, Any]:
    """Token-level shape of the map, kept as the pooler-collapse regression check."""
    segment = values[mask].float()
    if segment.numel() == 0:
        return {"tokens": 0, "uniform": 0.0, "max": 0.0, "max_to_uniform": 0.0,
                "effective_tokens": 0.0, "nonzero_tokens": 0, "near_uniform": True}
    uniform = 1.0 / float(segment.numel())
    entropy = -(segment.clamp_min(1e-30) * segment.clamp_min(1e-30).log()).sum()
    max_to_uniform = float(segment.max().item() / uniform)
    return {
        "tokens": int(segment.numel()),
        "uniform": round(uniform, 9),
        "max": _json_float(segment.max(), 9),
        "max_to_uniform": round(max_to_uniform, 4),
        "effective_tokens": round(float(torch.exp(entropy).item()), 2),
        "nonzero_tokens": int((segment > 0).sum().item()),
        "near_uniform": max_to_uniform < 1.05,
    }


class Phase5Explainer:
    """Loads the fine-tuned scorer once and produces scores plus span highlights."""

    def __init__(self) -> None:
        self.model: ResumeJDScorer | None = None
        self.tokenizer = None
        self.device: torch.device | None = None
        self.config: dict[str, Any] | None = None
        self._load_lock = threading.Lock()

    @property
    def loaded(self) -> bool:
        return self.model is not None

    @property
    def status(self) -> dict[str, Any]:
        cuda_available = torch.cuda.is_available()
        return {
            "loaded": self.loaded,
            "device": str(self.device) if self.device else (
                "cuda" if cuda_available else "unavailable"
            ),
            "cuda_available": cuda_available,
            "gpu": torch.cuda.get_device_name(0) if cuda_available else None,
            "run_dir": str(RUN_DIR),
            "defaults": {
                "resume_min_words": DEFAULT_RESUME_MIN_WORDS,
                "jd_min_words": DEFAULT_JD_MIN_WORDS,
                "merge_below_words": DEFAULT_MERGE_BELOW_WORDS,
                "order": DEFAULT_ORDER,
            },
        }

    def load(self) -> None:
        if self.loaded:
            return
        with self._load_lock:
            if self.loaded:
                return
            if not torch.cuda.is_available() and os.environ.get(
                "PLAYGROUND_ALLOW_CPU", "0"
            ) != "1":
                raise InferenceError(
                    "CUDA is unavailable. This playground is configured for GPU "
                    "inference; set PLAYGROUND_ALLOW_CPU=1 only for a slow local smoke test."
                )

            checkpoint_path = RUN_DIR / "best.pt"
            config_path = RUN_DIR / "config_used.json"
            if not checkpoint_path.exists():
                raise InferenceError(f"Checkpoint not found: {checkpoint_path}")
            if not config_path.exists():
                raise InferenceError(f"Run config not found: {config_path}")

            self.config = json.loads(config_path.read_text())
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            cfg = checkpoint.get("config", self.config)
            self.config = cfg
            self.device = torch.device(os.environ.get("PLAYGROUND_DEVICE", "cuda"))
            if self.device.type == "cuda" and not torch.cuda.is_available():
                raise InferenceError("PLAYGROUND_DEVICE=cuda but CUDA is unavailable")

            self.tokenizer = AutoTokenizer.from_pretrained(cfg["encoder"])
            self.model = ResumeJDScorer(
                cfg["encoder"],
                self.tokenizer.cls_token_id,
                self.tokenizer.sep_token_id,
                self.tokenizer.pad_token_id,
                np.asarray(checkpoint["label_mean"], dtype=np.float32),
                n_aspects=len(cfg["aspects"]),
                a_dim=cfg["a_dim"],
                hidden=cfg["hidden"],
                dropout=cfg["dropout"],
                n_train_layers=cfg["n_train_layers"],
                use_rel_logit=cfg["use_rel_logit"],
                # Phase 4/5 pooler settings. Defaults match the shipped checkpoint
                # so an older config without these keys still loads.
                attn=cfg.get("attn", "entmax15"),
                center=cfg.get("center_pooler", True),
                temperature=cfg.get("temperature", 1.0),
                score_init=cfg.get("score_init", 0.05),
            ).to(self.device).eval()
            self.model.load_state_dict(checkpoint["model"])
            self.model.eval()

    def _encode(
        self, resume: str, jd: str
    ) -> tuple[dict[str, torch.Tensor], list[int | None], list[str | None], list[list[int]]]:
        assert self.tokenizer is not None and self.config is not None
        encoded = self.tokenizer(
            resume,
            jd,
            truncation="longest_first",
            max_length=int(self.config["max_len"]),
            padding=True,
            return_offsets_mapping=True,
            return_tensors="pt",
        )
        sequence_ids = encoded.sequence_ids(0)
        input_ids = encoded["input_ids"][0].tolist()
        token_names = self.tokenizer.convert_ids_to_tokens(input_ids)
        offsets = encoded.pop("offset_mapping")[0].tolist()
        model_inputs = {
            key: value.to(self.device)
            for key, value in encoded.items()
            if key in {"input_ids", "attention_mask"}
        }
        return model_inputs, sequence_ids, [
            token_names[i] if sequence_ids[i] is not None else None
            for i in range(len(token_names))
        ], offsets

    @torch.no_grad()
    def _forward_explain(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Reproduce ResumeJDScorer.forward while retaining the attention maps."""
        assert self.model is not None
        model = self.model
        hidden = model.backbone(
            input_ids=input_ids, attention_mask=attention_mask
        ).last_hidden_state

        sep = (input_ids == model.sep_id).long()
        segment = sep.cumsum(dim=1) - sep
        special = (
            (input_ids == model.cls_id)
            | (input_ids == model.sep_id)
            | (input_ids == model.pad_id)
        )
        valid = attention_mask.bool() & ~special
        resume_mask = valid & (segment == 0)
        jd_mask = valid & (segment == 1)

        # Call the model's own poolers rather than re-deriving the maths here.
        # An inline copy (softmax over tanh(proj(H)) with no centring or
        # LayerNorm) silently becomes WRONG the moment the pooler changes, which
        # is exactly what Phase 4 changed. Pooler.forward returns (z, a).
        z_resume, resume_attention = model.pool_r(hidden, resume_mask)
        z_jd, jd_attention = model.pool_j(hidden, jd_mask)
        features = torch.cat(
            [z_resume, z_jd, z_resume - z_jd, z_resume * z_jd], dim=-1
        )
        if model.use_rel_logit:
            if model.pooling == "cls":
                pooled = hidden[:, 0]
            else:
                mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
                pooled = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1e-6)
            relevance = model.full.classifier(model.full.drop(model.full.head(pooled)))
            features = torch.cat(
                [features, relevance.unsqueeze(1).expand(-1, model.T, -1)], dim=-1
            )
        scores = torch.stack(
            [model.heads[t](features[:, t]).squeeze(-1) for t in range(model.T)], dim=1
        )
        return scores, resume_mask, jd_mask, resume_attention, jd_attention

    @staticmethod
    def _bucket_tokens(
        spans: list[tuple[int, int]],
        offsets: list[list[int]],
        sequence_ids: list[int | None],
        side: int,
    ) -> list[list[int]]:
        """Map every real token of one side onto the span that contains it."""
        starts = [start for start, _ in spans]
        buckets: list[list[int]] = [[] for _ in spans]
        for index, (offset, sequence_id) in enumerate(zip(offsets, sequence_ids)):
            if sequence_id != side:
                continue
            start, end = offset
            if end <= start:          # CLS/SEP/PAD carry an empty (0, 0) offset
                continue
            slot = bisect_right(starts, start) - 1
            if 0 <= slot < len(spans):
                buckets[slot].append(index)
        return buckets

    def _segments_for_side(
        self,
        source: str,
        spans: list[tuple[int, int]],
        buckets: list[list[int]],
        token_names: list[str | None],
        attention: torch.Tensor,
    ) -> list[dict[str, Any]]:
        records = []
        for slot, (start, end) in enumerate(spans):
            indices = buckets[slot]
            weights = [float(attention[i]) for i in indices]
            mass = float(sum(weights))
            count = len(indices)
            ranked = sorted(zip(weights, indices), key=lambda pair: -pair[0])
            top = [
                (token_names[i] or "").lstrip("Ġ▁").strip()
                for weight, i in ranked[:MAX_TOP_TOKENS] if weight > 0
            ]
            records.append({
                "index": slot,
                "text": source[start:end],
                "start": start,
                "end": end,
                "words": count_words(source[start:end]),
                "tokens": count,
                # Attention sums to 1 across a side, so mass is a fraction of
                # that side's total attention.
                "mass": round(mass, 6),
                "density": round(mass / count, 6) if count else 0.0,
                # False when truncation cut the span off before the encoder saw
                # it -- distinct from "seen and given zero weight".
                "seen": count > 0,
                "top_tokens": [t for t in top if t],
            })
        return records

    def evaluate(
        self,
        resume: str,
        jd: str,
        resume_min_words: int = DEFAULT_RESUME_MIN_WORDS,
        jd_min_words: int = DEFAULT_JD_MIN_WORDS,
        merge_below_words: int = DEFAULT_MERGE_BELOW_WORDS,
        order: str = DEFAULT_ORDER,
    ) -> dict[str, Any]:
        self.load()
        assert self.model is not None and self.config is not None
        if not resume.strip() or not jd.strip():
            raise InferenceError("Both resume and JD must contain text")
        resume_min_words = max(2, min(300, int(resume_min_words)))
        jd_min_words = max(2, min(300, int(jd_min_words)))
        merge_below_words = max(0, min(20, int(merge_below_words)))
        if order not in ORDERS:
            raise InferenceError(f"Unknown split order '{order}'. Use {' or '.join(ORDERS)}.")

        model_inputs, sequence_ids, token_names, offsets = self._encode(resume, jd)
        scores, resume_mask, jd_mask, resume_attention, jd_attention = (
            self._forward_explain(**model_inputs)
        )

        scores = scores[0].float().clamp(1, 5)
        resume_attention = resume_attention[0].float()
        jd_attention = jd_attention[0].float()
        resume_mask = resume_mask[0]
        jd_mask = jd_mask[0]

        # Segmentation depends only on the text, so it runs once and is reused
        # across all four heads -- only the accumulated weights differ per head.
        resume_spans = segment_spans(resume, resume_min_words, merge_below_words, order)
        jd_spans = segment_spans(jd, jd_min_words, merge_below_words, order)
        resume_buckets = self._bucket_tokens(resume_spans, offsets, sequence_ids, 0)
        jd_buckets = self._bucket_tokens(jd_spans, offsets, sequence_ids, 1)

        head_results = []
        for head, name in enumerate(self.config["aspects"]):
            head_results.append({
                "id": name,
                "label": name.replace("_", " ").title(),
                "score": _json_float(scores[head]),
                "resume": self._segments_for_side(
                    resume, resume_spans, resume_buckets, token_names,
                    resume_attention[head],
                ),
                "jd": self._segments_for_side(
                    jd, jd_spans, jd_buckets, token_names, jd_attention[head],
                ),
                "stats": {
                    "resume": _attention_stats(resume_attention[head], resume_mask),
                    "jd": _attention_stats(jd_attention[head], jd_mask),
                },
            })

        return {
            "scores": [head["score"] for head in head_results],
            "average": _json_float(scores.mean()),
            "heads": head_results,
            "meta": {
                "device": str(self.device),
                "gpu": torch.cuda.get_device_name(0) if self.device.type == "cuda" else None,
                "max_len": int(self.config["max_len"]),
                "strategies": list(STRATEGIES),
                "segmentation": {
                    "order": order,
                    "resume_min_words": resume_min_words,
                    "jd_min_words": jd_min_words,
                    "merge_below_words": merge_below_words,
                    "resume_segments": len(resume_spans),
                    "jd_segments": len(jd_spans),
                    "resume_segments_truncated": sum(1 for b in resume_buckets if not b),
                    "jd_segments_truncated": sum(1 for b in jd_buckets if not b),
                },
                "token_count": {
                    "resume": int(resume_mask.sum().item()),
                    "jd": int(jd_mask.sum().item()),
                },
                "method_note": (
                    "Pooler attention, forward pass only. Span score is the summed "
                    "attention of its tokens ('mass') or that sum divided by the token "
                    "count ('density'). Attention shows where the pooler looked; it is "
                    "not a causal attribution."
                ),
            },
        }


explainer = Phase5Explainer()
