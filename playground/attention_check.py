"""Regression check for the playground's pooler maps and span aggregation.

Run with:
  training/.venv/bin/python playground/attention_check.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inference import Phase5Explainer  # noqa: E402


sample = json.loads((Path(__file__).parent / "samples" / "match.json").read_text())
engine = Phase5Explainer()
engine.load()
inputs, sequence_ids, token_names, offsets = engine._encode(sample["resume"], sample["jd"])

with torch.no_grad():
    native_scores = engine.model(**inputs)
explained_scores, resume_mask, jd_mask, resume_attention, jd_attention = (
    engine._forward_explain(**inputs)
)

assert torch.equal(resume_mask & jd_mask, torch.zeros_like(resume_mask)), "segment masks overlap"
assert torch.equal(resume_mask, resume_mask & ~jd_mask), "resume mask includes JD tokens"
assert torch.equal(jd_mask, jd_mask & ~resume_mask), "JD mask includes resume tokens"
assert (native_scores - explained_scores).abs().max().item() < 1e-4, "score reconstruction changed"

for name, weights, mask in (
    ("resume", resume_attention, resume_mask),
    ("jd", jd_attention, jd_mask),
):
    sums = (weights * mask.unsqueeze(1)).sum(-1)
    assert torch.allclose(sums, torch.ones_like(sums), atol=1e-4), f"{name} weights do not sum to 1"
    outside = weights.masked_select(~mask.unsqueeze(1)).abs().max().item()
    assert outside == 0, f"{name} weights leak outside their segment"

result = engine.evaluate(sample["resume"], sample["jd"])
for side, source in (("resume", sample["resume"]), ("jd", sample["jd"])):
    spans = result["heads"][0][side]
    # Spans must tile the source exactly, or the UI silently drops text.
    assert "".join(s["text"] for s in spans) == source, f"{side} spans do not tile the source"
    assert all(spans[i]["end"] == spans[i + 1]["start"] for i in range(len(spans) - 1))

for head in result["heads"]:
    for side in ("resume", "jd"):
        # Every token's weight lands in exactly one span, so the masses must
        # re-sum to the 1.0 the pooler emitted -- minus whatever truncation cut.
        assert abs(sum(s["mass"] for s in head[side]) - 1) < 1e-3, \
            f"{head['id']}/{side} span masses do not re-sum to 1"
        assert all(s["tokens"] == 0 for s in head[side] if not s["seen"])

meta = result["meta"]["segmentation"]
print("pooler attention + span aggregation check passed")
print(f"resume tokens={int(resume_mask.sum())} jd tokens={int(jd_mask.sum())}")
print(f"score max abs diff={(native_scores - explained_scores).abs().max().item():.8f}")
print(f"segments: resume={meta['resume_segments']} "
      f"(truncated {meta['resume_segments_truncated']}) "
      f"jd={meta['jd_segments']} (truncated {meta['jd_segments_truncated']})")
for head in result["heads"]:
    top = max((s for s in head["resume"] if s["seen"]), key=lambda s: s["mass"])
    print(f"\n{head['id']}  score={head['score']:.2f}  "
          f"resume max/uniform={head['stats']['resume']['max_to_uniform']:.1f}  "
          f"nonzero tokens={head['stats']['resume']['nonzero_tokens']}")
    print(f"   top resume span ({top['mass']:.3f} mass, {top['words']}w/{top['tokens']}t): "
          f"{' '.join(top['text'].split())[:96]}")
