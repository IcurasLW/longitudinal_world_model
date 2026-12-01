import torch
from torch import nn
from torch.nn import functional as F


def _pack_tokens(tokens, valid, width):
    """Gather valid tokens in order with padding to the batch's longest row."""
    length = valid.shape[1]
    slots = (valid.cumsum(dim=1) - 1).masked_fill(~valid, width)
    positions = torch.arange(length, device=valid.device).expand_as(slots)
    packed_positions = slots.new_full((len(valid), width + 1), length)
    packed_positions.scatter_(1, slots, positions)
    packed_positions = packed_positions[:, :width]
    packed_valid = packed_positions < length
    source = packed_positions.clamp_max(length - 1)
    packed = tokens.gather(1, source[..., None].expand(-1, -1, tokens.shape[-1]))
    return packed.masked_fill_(~packed_valid[..., None], 0), packed_valid, source


class PatientStateTransformerBlock(nn.Module):
    """Refine each step's CLS using local tokens and causal observation attention."""

    def __init__(self, cfg):
        super().__init__()
        ffn_dim = cfg.backbone_ffn_dim or 4 * cfg.dim
        self.heads = cfg.heads
        self.head_dim = cfg.dim // cfg.heads
        self.attention_dropout = (cfg.dropout if cfg.backbone_attention_dropout is None
                                  else cfg.backbone_attention_dropout)
        self.step_norm = nn.LayerNorm(cfg.dim)
        self.step_attention = nn.MultiheadAttention(cfg.dim, cfg.heads, dropout=self.attention_dropout,
                                                   batch_first=True)
        self.query_norm = nn.LayerNorm(cfg.dim)
        self.observation_norm = nn.LayerNorm(cfg.dim)
        self.query = nn.Linear(cfg.dim, cfg.dim)
        self.key_value = nn.Linear(cfg.dim, 2 * cfg.dim)
        self.output = nn.Linear(cfg.dim, cfg.dim)
        self.dropout = nn.Dropout(cfg.dropout)
        self.ffn = nn.Sequential(
            nn.LayerNorm(cfg.dim),
            nn.Linear(cfg.dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(ffn_dim, cfg.dim),
            nn.Dropout(cfg.dropout),
        )

    def forward(self, states, step_tokens, step_padding, observations, allowed, has_observation):
        # Evaluate only the CLS row of self-attention over [CLS, tokens] at this step.
        cls = states.reshape(-1, 1, states.shape[-1])
        local = self.step_norm(torch.cat((cls, step_tokens), dim=1))
        message = self.step_attention(local[:, :1], local, local,
                                      key_padding_mask=step_padding, need_weights=False)[0]
        states = states + self.dropout(message.reshape_as(states))

        message = self._attend_observations(states, observations, allowed)
        states = states + self.dropout(message.masked_fill(~has_observation, 0))
        return states + self.ffn(states)

    def _attend_observations(self, states, observations, allowed):
        batch_size, steps, dim = states.shape
        query = self.query(self.query_norm(states)).reshape(batch_size, steps, self.heads, self.head_dim)
        query = query.transpose(1, 2)
        # Project one set of keys and values for all timestamp queries in this batch.
        projected = self.key_value(self.observation_norm(observations))
        key, value = projected.reshape(batch_size, observations.shape[1], 2, self.heads, self.head_dim).permute(
            2, 0, 3, 1, 4).unbind(0)

        dropout = self.attention_dropout if self.training else 0.0
        if key.shape[-2] and hasattr(F, "scaled_dot_product_attention"):
            message = F.scaled_dot_product_attention(query, key, value, attn_mask=allowed, dropout_p=dropout)
        else:
            scores = (query * self.head_dim ** -0.5) @ key.transpose(-2, -1)
            weights = scores.masked_fill(~allowed, -torch.inf).softmax(dim=-1)
            message = F.dropout(weights, p=dropout, training=self.training) @ value
        return self.output(message.transpose(1, 2).reshape(batch_size, steps, dim))


class PatientStateTransformer(nn.Module):
    """Stack independent Transformer blocks over aligned, forward-filled observations."""

    def __init__(self, cfg):
        super().__init__()
        self.cls_token = nn.Parameter(torch.randn(1, 1, cfg.dim) * 0.02)
        self.layers = nn.ModuleList(PatientStateTransformerBlock(cfg) for _ in range(cfg.backbone_layers))
        self.norm = nn.LayerNorm(cfg.dim)

    def forward(self, embeddings, token_mask, observed_mask, collected_at, time_mask):
        """Read [B,T,D] states with causal attention within each batch row."""
        batch_size, steps, _, _, dim = embeddings.shape
        if not time_mask.numel():
            return embeddings.new_zeros((batch_size, steps, dim))

        tokens = embeddings.flatten(2, 3)
        valid = token_mask.flatten(2) & time_mask[..., None]
        observed = observed_mask.flatten(2) & valid
        step_width, memory_width = torch.stack((valid.sum(-1).amax(), observed.flatten(1).sum(-1).amax())).tolist()
        step_tokens, step_valid, _ = _pack_tokens(tokens.flatten(0, 1), valid.flatten(0, 1), step_width)
        step_padding = F.pad(~step_valid, (1, 0), value=False)
        states = self.cls_token.to(dtype=tokens.dtype).expand(batch_size, steps, -1)

        # Every layer derives its temporal keys and values from observed input tokens.
        memory, memory_valid, source = _pack_tokens(tokens.flatten(1, 2), observed.flatten(1), memory_width)
        memory_time = collected_at.gather(1, torch.div(source, max(tokens.shape[2], 1), rounding_mode="floor"))

        allowed = (memory_time[:, None, :] <= collected_at[..., None]) & memory_valid[:, None, :] & time_mask[..., None]
        has_observation = allowed.any(dim=-1, keepdim=True)
        safe_mask = (allowed | ~has_observation)[:, None]
        for layer in self.layers:
            states = layer(states, step_tokens, step_padding, memory, safe_mask, has_observation)
        return self.norm(states).masked_fill(~time_mask[..., None], 0)
