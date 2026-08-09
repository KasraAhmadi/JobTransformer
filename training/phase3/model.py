"""Phase 3 architecture: partially-unfrozen ModernBERT + two per-aspect
attention poolers + 4 independent regression heads."""
import torch
import torch.nn as nn
from transformers import AutoModelForSequenceClassification


class Pooler(nn.Module):
    """Emits 4 token scores (one per aspect); each aspect gets its own softmax
    over its own segment."""

    def __init__(self, d=768, a_dim=128, n_aspects=4):
        super().__init__()
        self.proj = nn.Linear(d, a_dim)
        self.score = nn.Linear(a_dim, n_aspects, bias=False)

    def forward(self, H, seg_mask):                     # H (B,L,d), mask (B,L)
        e = self.score(torch.tanh(self.proj(H)))        # (B,L,T)
        e = e.transpose(1, 2)                           # (B,T,L)
        # -1e4, never -inf: a pair whose JD truncated to nothing leaves a fully
        # masked row, and -inf makes softmax return NaN that spreads batch-wide.
        e = e.masked_fill(~seg_mask.unsqueeze(1), -1e4)
        a = torch.softmax(e, dim=-1) * seg_mask.unsqueeze(1)
        return torch.bmm(a, H)                          # (B,T,d)


class ResumeJDScorer(nn.Module):
    def __init__(self, name, cls_id, sep_id, pad_id, label_mean,
                 n_aspects=4, a_dim=128, hidden=512, dropout=0.1,
                 n_train_layers=2, use_rel_logit=True):
        super().__init__()
        self.full = AutoModelForSequenceClassification.from_pretrained(
            name, attn_implementation="sdpa")
        # transformers 5.x dropped the reference_compile kwarg; it is a config field.
        self.full.config.reference_compile = False
        self.backbone = self.full.model
        d = self.full.config.hidden_size
        self.T, self.use_rel_logit = n_aspects, use_rel_logit
        self.pooling = self.full.config.classifier_pooling
        for n, v in [("cls_id", cls_id), ("sep_id", sep_id), ("pad_id", pad_id)]:
            self.register_buffer(n, torch.tensor(v), persistent=False)

        self._freeze(n_train_layers)

        self.pool_r = Pooler(d, a_dim, n_aspects)
        self.pool_j = Pooler(d, a_dim, n_aspects)

        f_dim = 4 * d + (1 if use_rel_logit else 0)
        self.heads = nn.ModuleList([
            nn.Sequential(nn.Linear(f_dim, hidden), nn.GELU(),
                          nn.Dropout(dropout), nn.Linear(hidden, 1))
            for _ in range(n_aspects)])

        for t, h in enumerate(self.heads):
            nn.init.normal_(h[0].weight, std=0.02); nn.init.zeros_(h[0].bias)
            nn.init.normal_(h[3].weight, std=0.02)
            # start at the best constant predictor for this aspect
            h[3].bias.data.fill_(float(label_mean[t]))

    def _freeze(self, k):
        if not hasattr(self.backbone, "layers") or not hasattr(self.backbone, "final_norm"):
            raise RuntimeError(
                "backbone lacks .layers/.final_norm -- _freeze would silently freeze "
                f"everything. children={[n for n, _ in self.backbone.named_children()]}")
        for p in self.full.parameters():
            p.requires_grad_(False)
        for layer in self.backbone.layers[-k:]:
            for p in layer.parameters():
                p.requires_grad_(True)
        for p in self.backbone.final_norm.parameters():
            p.requires_grad_(True)

    def _rel_logit(self, H, attention_mask):
        """The checkpoint's own pretrained relevance output.

        This model's config.classifier_pooling is 'mean', NOT 'cls'. Feeding
        H[:,0] into self.full.head would push the CLS vector through a head
        trained on the mean-pooled vector and yield a meaningless feature, so
        the pooling mode is honoured explicitly here (spec 1.6 check 2).
        """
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
        seg = sep.cumsum(dim=1) - sep                    # resume 0, jd 1, pad 2
        special = ((input_ids == self.cls_id) |
                   (input_ids == self.sep_id) |
                   (input_ids == self.pad_id))
        valid = attention_mask.bool() & ~special
        mR, mJ = valid & (seg == 0), valid & (seg == 1)

        zR, zJ = self.pool_r(H, mR), self.pool_j(H, mJ)  # (B,T,d)
        # signed difference: coverage is directional and must not collapse
        f = torch.cat([zR, zJ, zR - zJ, zR * zJ], dim=-1)

        if self.use_rel_logit:
            rel = self._rel_logit(H, attention_mask)     # (B,1)
            f = torch.cat([f, rel.unsqueeze(1).expand(-1, self.T, -1)], dim=-1)

        y = torch.stack([self.heads[t](f[:, t]).squeeze(-1)
                         for t in range(self.T)], dim=1)  # (B,T)
        if return_attn:
            return y, mR, mJ
        return y


def param_groups(model, lr_encoder, lr_new, weight_decay):
    """Three groups. Encoder params must never land in the lr_new group."""
    no_decay = ("bias", "LayerNorm.weight", "norm.weight")
    enc_decay, enc_nodecay = [], []
    for n, p in model.full.named_parameters():
        if not p.requires_grad:
            continue
        (enc_nodecay if any(k in n for k in no_decay) else enc_decay).append(p)
    new = (list(model.pool_r.parameters()) + list(model.pool_j.parameters())
           + list(model.heads.parameters()))
    groups = [
        {"params": enc_decay, "lr": lr_encoder, "weight_decay": weight_decay},
        {"params": enc_nodecay, "lr": lr_encoder, "weight_decay": 0.0},
        {"params": new, "lr": lr_new, "weight_decay": weight_decay},
    ]
    enc_ids = {id(p) for p in model.full.parameters()}
    assert not (enc_ids & {id(p) for p in new}), "encoder param leaked into the lr_new group"
    return groups
