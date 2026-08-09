# Architecture

Source of truth: [`../phase4/model.py`](../phase4/model.py) — the code phase 5
also runs. Everything below is measured from the shipped checkpoint.

```
(resume, jd)
     │  tokenizer pair template: [CLS] resume [SEP] jd [SEP], max_len 1024
     ▼
ModernBERT encoder  (gte-reranker-modernbert-base, 22 layers, d=768)
     │  layers 0..19 FROZEN · layers 20,21 + final_norm TRAINABLE
     ▼
H : (B, T, 768)   last_hidden_state, one forward pass
     │
     ├── segment masks from the [SEP] positions → mR (resume), mJ (jd)
     │   both exclude [CLS]/[SEP]/[PAD]
     │
     ├── Pooler_resume(H, mR) ──► z_r : (B, 4, 768),  a_r : (B, 4, T)
     ├── Pooler_jd    (H, mJ) ──► z_j : (B, 4, 768),  a_j : (B, 4, T)
     │       two independent poolers, 4 aspects each
     │
     ├── rel_logit(H)  ──► (B, 1)   the pretrained reranker head, mean-pooled
     │
     ▼
per aspect t:  [ z_r[t] ; z_j[t] ; z_r[t]−z_j[t] ; z_r[t]*z_j[t] ; rel_logit ]
     │          = 3073 dims
     ▼
head_t : Linear(3073, 512) → GELU → Dropout(0.1) → Linear(512, 1)
     │    4 independent heads, final bias initialised to that aspect's label mean
     ▼
(B, 4) raw scores, clamped to [1, 5] at eval time only
```

## Parameter budget

| | params | note |
| --- | --- | --- |
| total | 156.10 M | |
| **trainable** | **16.53 M** (10.6%) | |
| encoder | 149.61 M | last 2 of 22 layers + `final_norm` unfrozen |
| poolers | 0.20 M | two of them |
| heads | 6.30 M | four of them |

Freezing 20 of 22 layers is what makes this trainable on one L4. `_freeze()`
raises rather than silently no-op'ing if the backbone lacks `.layers` /
`.final_norm`, because a freeze that quietly does nothing is a very expensive
mistake to find later.

## The encoder

`Alibaba-NLP/gte-reranker-modernbert-base` — a reranker, so it is already
pretrained on exactly this shape of input (a text pair scored for relevance)
rather than on generic MLM. `global_attn_every_n_layers=3` keeps long inputs
affordable. `attn_implementation="sdpa"`.

Two traps, both handled in code:

- **`config.classifier_pooling` is `"mean"`, not `"cls"`.** Feeding `H[:, 0]`
  into the pretrained head would push the CLS vector through a head trained on
  the mean-pooled vector. `_rel_logit()` checks the config and mean-pools.
- **`reference_compile` is not a valid kwarg in transformers 5.x.** It is set on
  `model.config` after construction instead.

`rel_logit` is the pretrained relevance score, appended to every aspect's
feature vector. It gives each head a strong general-relevance prior for free.

## The pooler — the part that matters

```python
class Pooler(nn.Module):
    def forward(self, H, seg_mask):
        m = seg_mask.unsqueeze(-1).to(H.dtype)
        if self.center:                                   # (1)
            mu = (H * m).sum(1, keepdim=True) / m.sum(1, keepdim=True).clamp(min=1.0)
            X = H - mu
        else:
            X = H
        X = self.norm(X)                                  # (2) LayerNorm
        e = self.score(torch.tanh(self.proj(X))).transpose(1, 2) / self.temperature
        e = e.masked_fill(~seg_mask.unsqueeze(1), -1e4)   # (3) not -inf
        a = _project(e, self.attn) * seg_mask.unsqueeze(1)  # (4) entmax-1.5
        z = torch.bmm(a, H)                               # (5) pool the ORIGINAL H
        return z, a
```

Each pooler produces one attention distribution **per aspect** over its own
segment, so `requirement_coverage` can look at different tokens than
`seniority_fit`. `a` is the interpretability signal the playground renders.

Five decisions, each of which was necessary:

1. **Across-token centring.** ModernBERT token vectors have norm ~39 and mean
   pairwise cosine 0.923 — dominated by a shared component. Fed in raw they
   drove `tanh` to 100% saturation, every token emitted an identical energy, and
   attention came out *exactly* uniform. Centring restored energy std from 0.000
   to 0.55–6.86 and saturation from 100% to 1.8%. This is the root-cause fix;
   see [`INTERPRETABILITY.md`](INTERPRETABILITY.md).
2. **LayerNorm**, complementary to centring, not a substitute: LayerNorm centres
   each token across its *features*, step 1 removes the across-*token* mean.
3. **`-1e4`, not `-inf`.** A segment truncated to nothing gives a fully-masked
   row, and `-inf` returns NaN that spreads through the batch.
4. **entmax-1.5 instead of softmax.** Softmax cannot emit a true zero, so all
   ~500 tokens always keep some mass and no highlight is readable. entmax-1.5
   produces exact zeros. `sparsemax` is also implemented but is more aggressive
   and risks dropping evidence.
5. **Pool the original `H`.** The centred copy is used only to *score* tokens;
   `z` keeps the full representation.

`score_init=0.05` (not the usual 0.02): energies must start with O(1) spread.
Measured at init on a real pair — 0.02 → entropy 0.844 (340/511 tokens active),
0.05 → 0.679 (167/511), 0.20 → 0.370 (20/511). This matters more with entmax
than softmax, because tokens outside entmax's support get exactly zero gradient
and cannot easily come back.

## Feature construction

`[z_r ; z_j ; z_r − z_j ; z_r * z_j]` is the standard sentence-pair interaction
set: the difference carries "what the resume is missing", the product carries
"what they agree on". Concatenating `rel_logit` adds the pretrained relevance
prior. 4·768 + 1 = 3073 dims per aspect.

Four **independent** heads, not one 4-output head: the aspects have different
label distributions and, in `seniority_fit`'s case, a different missingness
pattern, so they should not share a final projection. Each head's output bias is
initialised to that aspect's training-set mean, so the model starts at the
"predict the mean" baseline instead of at zero.

## Optimiser groups

Three groups, because they want different treatment:

| group | lr | weight decay |
| --- | --- | --- |
| encoder (unfrozen layers) | 1e-5 | 0.01 |
| heads | 1e-3 | 0.01 |
| **poolers** | 1e-3 | **0.0** |

Weight decay on the pooler's scorer shrinks energies toward zero — that is,
toward uniform attention, which is the exact failure being fixed. Excluded.
