"""Phase 4 architecture: same skeleton as Phase 3, with the pooler repaired.

Three changes, all aimed at the collapse diagnosed in Phase 3, where the pooler
attention was EXACTLY uniform (entropy/logN = 1.0000):

  1. CENTERING. ModernBERT token vectors have norm ~39 and mean pairwise cosine
     0.923 -- they are dominated by a shared component. Feeding them straight
     into Linear(768,128) produced pre-activations around +-41, so tanh
     saturated for 100% of units and every token emitted an identical energy.
     Subtracting the per-segment token mean before scoring restores the spread
     (measured: energy std 0.0 -> 0.55..6.86, saturation 100% -> 1.8%).
     The mean is removed only for SCORING; pooling still runs over the original
     H, so z keeps the full representation.

  2. ALPHA-ENTMAX instead of softmax. Softmax cannot emit a true zero, so every
     one of ~500 tokens always keeps some mass. entmax-1.5 produces exact zeros,
     which is what makes a highlight readable.

  3. ENTROPY PENALTY (applied in train.py). Centering *allows* peaked attention;
     nothing in an MSE objective *rewards* it -- mean pooling is a perfectly good
     MSE solution, which is how Phase 3 ended up uniform. The penalty supplies
     the missing pressure.
"""
import torch
import torch.nn as nn
from transformers import AutoModelForSequenceClassification
from entmax import entmax15, sparsemax


def _project(e, kind):
    if kind == "softmax":
        return torch.softmax(e, dim=-1)
    if kind == "entmax15":
        return entmax15(e, dim=-1)
    if kind == "sparsemax":
        return sparsemax(e, dim=-1)
    raise ValueError(kind)


class Pooler(nn.Module):
    def __init__(self, d=768, a_dim=128, n_aspects=4, attn="entmax15",
                 center=True, temperature=1.0, score_init=0.5):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.proj = nn.Linear(d, a_dim)
        self.score = nn.Linear(a_dim, n_aspects, bias=False)
        self.attn, self.center, self.temperature = attn, center, temperature
        # Energies must start with O(1) spread. At std=0.02 they start near zero,
        # so the map begins uniform and the gradient through a flat softmax is
        # tiny -- the model can stay stuck at mean pooling. Larger init gives the
        # attention something to sharpen from.
        nn.init.normal_(self.score.weight, std=score_init)

    def forward(self, H, seg_mask):
        m = seg_mask.unsqueeze(-1).to(H.dtype)
        if self.center:
            # remove the ACROSS-TOKEN mean: kills the shared component that makes
            # ModernBERT tokens 0.92-cosine-similar to each other
            mu = (H * m).sum(1, keepdim=True) / m.sum(1, keepdim=True).clamp(min=1.0)
            X = H - mu
        else:
            X = H
        # LayerNorm rescales per token (norm ~39 -> ~1) so tanh cannot saturate.
        # This is complementary to centring, not a substitute: LayerNorm centres
        # each token across its features, centring removes the across-token mean.
        X = self.norm(X)
        e = self.score(torch.tanh(self.proj(X))).transpose(1, 2) / self.temperature
        # -1e4, not -inf: a segment truncated to nothing gives a fully masked row
        # and -inf would return NaN that spreads through the batch.
        e = e.masked_fill(~seg_mask.unsqueeze(1), -1e4)
        a = _project(e, self.attn) * seg_mask.unsqueeze(1)
        z = torch.bmm(a, H)            # pool the ORIGINAL H, not the centred copy
        return z, a


class ResumeJDScorer(nn.Module):
    def __init__(self, name, cls_id, sep_id, pad_id, label_mean,
                 n_aspects=4, a_dim=128, hidden=512, dropout=0.1,
                 n_train_layers=2, use_rel_logit=True,
                 attn="entmax15", center=True, temperature=1.0, score_init=0.5):
        super().__init__()
        self.full = AutoModelForSequenceClassification.from_pretrained(
            name, attn_implementation="sdpa")
        self.full.config.reference_compile = False
        self.backbone = self.full.model
        d = self.full.config.hidden_size
        self.T, self.use_rel_logit = n_aspects, use_rel_logit
        self.pooling = self.full.config.classifier_pooling
        for n, v in [("cls_id", cls_id), ("sep_id", sep_id), ("pad_id", pad_id)]:
            self.register_buffer(n, torch.tensor(v), persistent=False)
        self._freeze(n_train_layers)

        kw = dict(attn=attn, center=center, temperature=temperature, score_init=score_init)
        self.pool_r = Pooler(d, a_dim, n_aspects, **kw)
        self.pool_j = Pooler(d, a_dim, n_aspects, **kw)

        f_dim = 4 * d + (1 if use_rel_logit else 0)
        self.heads = nn.ModuleList([
            nn.Sequential(nn.Linear(f_dim, hidden), nn.GELU(),
                          nn.Dropout(dropout), nn.Linear(hidden, 1))
            for _ in range(n_aspects)])
        for t, h in enumerate(self.heads):
            nn.init.normal_(h[0].weight, std=0.02); nn.init.zeros_(h[0].bias)
            nn.init.normal_(h[3].weight, std=0.02)
            h[3].bias.data.fill_(float(label_mean[t]))

    def _freeze(self, k):
        if not hasattr(self.backbone, "layers") or not hasattr(self.backbone, "final_norm"):
            raise RuntimeError(
                "backbone lacks .layers/.final_norm -- freeze would silently no-op. "
                f"children={[n for n, _ in self.backbone.named_children()]}")
        for p in self.full.parameters():
            p.requires_grad_(False)
        if k > 0:
            for layer in self.backbone.layers[-k:]:
                for p in layer.parameters():
                    p.requires_grad_(True)
            for p in self.backbone.final_norm.parameters():
                p.requires_grad_(True)

    def _rel_logit(self, H, attention_mask):
        """This checkpoint's config.classifier_pooling is 'mean', not 'cls';
        using H[:,0] would push the CLS vector through a head trained on the
        mean-pooled vector."""
        if self.pooling == "cls":
            pooled = H[:, 0]
        else:
            m = attention_mask.unsqueeze(-1).to(H.dtype)
            pooled = (H * m).sum(1) / m.sum(1).clamp(min=1e-6)
        return self.full.classifier(self.full.drop(self.full.head(pooled)))

    def forward(self, input_ids, attention_mask, return_attn=False):
        H = self.backbone(input_ids=input_ids,
                          attention_mask=attention_mask).last_hidden_state
        sep = (input_ids == self.sep_id).long()
        seg = sep.cumsum(dim=1) - sep
        special = ((input_ids == self.cls_id) | (input_ids == self.sep_id)
                   | (input_ids == self.pad_id))
        valid = attention_mask.bool() & ~special
        mR, mJ = valid & (seg == 0), valid & (seg == 1)

        zR, aR = self.pool_r(H, mR)
        zJ, aJ = self.pool_j(H, mJ)
        f = torch.cat([zR, zJ, zR - zJ, zR * zJ], dim=-1)
        if self.use_rel_logit:
            rel = self._rel_logit(H, attention_mask)
            f = torch.cat([f, rel.unsqueeze(1).expand(-1, self.T, -1)], dim=-1)
        y = torch.stack([self.heads[t](f[:, t]).squeeze(-1) for t in range(self.T)], dim=1)
        # Unlike Phase 3, the attention maps are returned -- the training loop
        # needs them for the entropy penalty, and the UI needs the real thing.
        if return_attn:
            return y, aR, aJ, mR, mJ
        return y


def attention_entropy(a, mask):
    """Mean Shannon entropy NORMALISED by log(N), so it lands in [0, 1].

    1.0 is exactly uniform (the Phase 3 failure); 0.0 is all mass on one token.
    Normalising matters: raw entropy grows with segment length, so an unnormalised
    penalty would push hardest on the longest resumes purely because they are long.

    Rows with an empty or single-token segment are skipped. entmax emits exact
    zeros, so the clamp is load-bearing -- 0*log(0) must contribute 0, not NaN.
    """
    ent = -(a * torch.log(a.clamp(min=1e-12))).sum(-1)       # (B,T)
    n = mask.sum(-1, keepdim=True).clamp(min=2).to(a.dtype)  # (B,1)
    ent = ent / torch.log(n)
    ok = (mask.sum(-1) > 1)
    if ok.sum() == 0:
        return a.new_zeros(())
    return ent[ok].mean()


def param_groups(model, lr_encoder, lr_new, weight_decay, pooler_weight_decay=0.0):
    """Poolers get their own group. Weight decay on the scorer shrinks the
    energies toward zero, which is precisely the uniform-attention failure mode
    we are fixing, so it defaults to 0 here."""
    no_decay = ("bias", "LayerNorm.weight", "norm.weight")
    enc_d, enc_n = [], []
    for n, p in model.full.named_parameters():
        if p.requires_grad:
            (enc_n if any(k in n for k in no_decay) else enc_d).append(p)
    pool = list(model.pool_r.parameters()) + list(model.pool_j.parameters())
    heads = list(model.heads.parameters())
    groups = [
        {"params": enc_d, "lr": lr_encoder, "weight_decay": weight_decay},
        {"params": enc_n, "lr": lr_encoder, "weight_decay": 0.0},
        {"params": pool, "lr": lr_new, "weight_decay": pooler_weight_decay},
        {"params": heads, "lr": lr_new, "weight_decay": weight_decay},
    ]
    groups = [g for g in groups if g["params"]]
    enc_ids = {id(p) for p in model.full.parameters()}
    assert not (enc_ids & {id(p) for p in pool + heads}), "encoder param in a new-param group"
    return groups
