"""Transformer blocks for record encoding and causal patient state encoding."""
from torch import nn
from torch.nn import functional as F


class TransformerBlock(nn.Module):
    def __init__(self, cfg, ffn_dim, attention_dropout):
        super().__init__()
        self.heads = cfg.heads
        self.head_dim = cfg.dim // cfg.heads
        self.attention_dropout = attention_dropout
        self.attention_norm = nn.LayerNorm(cfg.dim)
        self.qkv = nn.Linear(cfg.dim, 3 * cfg.dim)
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

    def forward(self, tokens, key_mask=None, *, causal=False):
        qkv = self.qkv(self.attention_norm(tokens))
        query, key, value = qkv.unflatten(-1, (3, self.heads, self.head_dim)).permute(2, 0, 3, 1, 4).unbind(0)
        message = F.scaled_dot_product_attention(
            query, key, value, attn_mask=key_mask, is_causal=causal,
            dropout_p=self.attention_dropout if self.training else 0.0,
        )
        tokens = tokens + self.dropout(self.output(message.transpose(1, 2).flatten(2)))
        return tokens + self.ffn(tokens)


class PatientStateTransformer(nn.Module):
    """Causal self-attention over modality states ordered by time and modality."""

    def __init__(self, cfg):
        super().__init__()
        ffn_dim = cfg.backbone_ffn_dim or 4 * cfg.dim
        dropout = cfg.dropout if cfg.backbone_attention_dropout is None else cfg.backbone_attention_dropout
        self.layers = nn.ModuleList(TransformerBlock(cfg, ffn_dim, dropout) for _ in range(cfg.backbone_layers))
        self.norm = nn.LayerNorm(cfg.dim)

    def forward(self, states, time_mask):
        """Read one [W,T,D] state from the last modality position at each step."""
        modalities = states.shape[2]
        if not time_mask.numel():
            return states[:, :, -1]

        # Each real step has one state per modality. Right padding lies after
        # all real tokens and is hidden by the causal mask at those positions.
        tokens = states.flatten(1, 2)
        for layer in self.layers:
            tokens = layer(tokens, causal=True)
        return self.norm(tokens[:, modalities - 1::modalities]).masked_fill(~time_mask[..., None], 0)
