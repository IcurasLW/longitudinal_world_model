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
    """Add observation time embeddings and carry each modality's tokens forward."""

    def __init__(self, dim, time_scale_hours):
        super().__init__()
        self.time2vec = Time2Vec(dim, time_scale_hours)

    def add_time_embedding(self, tokens, token_mask, collected_at):
        observed = token_mask & collected_at.isfinite()[..., None]
        time_embedding = self.time2vec(collected_at.masked_fill(~observed.any(dim=-1), 0)).to(dtype=tokens.dtype)
        return torch.addcmul(tokens, time_embedding[..., None, :], observed[..., None].to(dtype=tokens.dtype))

    def forward(self, embeddings, token_mask, time_mask):
        """Return embeddings [B,T,M,S,D], token mask [B,T,M,S] and copied slots [B,T,M]."""
        valid_time = time_mask[..., None]
        observed = token_mask.any(dim=-1) & valid_time
        steps = torch.arange(embeddings.shape[1], device=embeddings.device)[None, :, None]
        latest = torch.where(observed, steps, -1).cummax(dim=1).values
        has_source = (latest >= 0) & valid_time

        source = latest.clamp_min(0)[..., None]
        filled_tokens = embeddings.gather(1, source[..., None].expand_as(embeddings))
        filled_tokens.masked_fill_(~has_source[..., None, None], 0)
        filled_mask = token_mask.gather(1, source.expand_as(token_mask)) & has_source[..., None]
        return filled_tokens, filled_mask, has_source & ~observed
