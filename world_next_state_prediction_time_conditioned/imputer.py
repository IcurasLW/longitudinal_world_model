import torch
from torch import nn


class Time2Vec(nn.Module):
    """Map timestamps to one linear coordinate and learned sine coordinates."""

    def __init__(self, dim, time_scale_hours):
        super().__init__()
        self.time_scale_hours = time_scale_hours
        self.projection = nn.Linear(1, dim)

    def forward(self, collected_at):
        time = (collected_at / self.time_scale_hours).to(dtype=self.projection.weight.dtype)
        phase = self.projection(time[..., None])
        return torch.cat((phase[..., :1], phase[..., 1:].sin()), dim=-1)


class Imputer(nn.Module):
    """Carry the last observed CLS forward and refine it using current tokens."""

    def __init__(self, cfg):
        super().__init__()
        dim = cfg.dim
        self.time2vec = Time2Vec(dim, cfg.time_scale_hours)
        self.modality = nn.Parameter(torch.randn(len(cfg.modalities), dim) * 0.02)
        self.status = nn.Parameter(torch.randn(3, dim) * 0.02)
        self.query_norm = nn.LayerNorm(dim)
        self.cross_attention = nn.MultiheadAttention(dim, cfg.heads, dropout=cfg.dropout, batch_first=True)
        self.correction = nn.Sequential(nn.LayerNorm(2 * dim), nn.Linear(2 * dim, 2 * dim),
                                        nn.GELU(), nn.Linear(2 * dim, dim))

    def tag_tokens(self, tokens, collected_at, modality):
        time = self.time2vec(collected_at).to(dtype=tokens.dtype)
        return tokens + time[:, None, :] + self.modality[modality].to(dtype=tokens.dtype)

    def forward(self, states, observed, collected_at, evidence, evidence_mask, times, time_mask):
        """Repair missing CLS states [W,T,M,D] with one token bank per observation time."""
        if not time_mask.numel():
            return states

        steps = torch.arange(states.shape[1], device=states.device)[None, :, None]
        latest = torch.where(observed, steps, -1).cummax(dim=1).values
        has_source = latest >= 0
        source = latest.clamp_min(0)
        prior = states.gather(1, source[..., None].expand_as(states)).masked_fill(~has_source[..., None], 0)
        source_time = collected_at.gather(1, source)
        age = (times[..., None] - source_time).masked_fill(~has_source, 0)
        age_embedding = self.time2vec(age).to(dtype=states.dtype).masked_fill(~has_source[..., None], 0)

        # Distinguish genuine observations, repairs based on history, and
        # repairs made with current evidence alone.
        status = torch.where(observed, 0, torch.where(has_source, 1, 2))
        tags = self.modality.to(dtype=states.dtype) + self.status[status].to(dtype=states.dtype)
        query = self.query_norm(prior + tags + age_embedding)
        has_evidence = evidence_mask.any(dim=1)
        padding = ~evidence_mask & has_evidence[:, None]
        context = self.cross_attention(query.flatten(0, 1), evidence, evidence,
                                       key_padding_mask=padding, need_weights=False)[0].reshape_as(query)
        delta = self.correction(torch.cat((query, context), dim=-1))
        delta = delta.masked_fill(~has_evidence.reshape(*times.shape, 1, 1), 0)
        repaired = torch.where(observed[..., None], states, prior + delta)
        time_embedding = self.time2vec(times).to(dtype=states.dtype)[..., None, :]
        return (repaired + tags + age_embedding + time_embedding).masked_fill(~time_mask[..., None, None], 0)
