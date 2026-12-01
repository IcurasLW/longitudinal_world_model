"""Encode each native modality record into a sequence of tokens."""
import math
import torch
from torch import nn
from torch.nn import functional as F


def patch_count(length, size, step):
    """Count windows, including one padded window for inputs shorter than size."""
    count = (length - size + step - 1) // step + 1
    return count.clamp_min(1) if isinstance(count, torch.Tensor) else max(1, count)


def padded_length(length, size, step):
    return size + (patch_count(length, size, step) - 1) * step



def positions(length, dim, ref):
    p = torch.arange(length, device=ref.device, dtype=ref.dtype)[:, None]
    f = torch.exp(torch.arange(0, dim, 2, device=ref.device, dtype=ref.dtype)
                  * (-math.log(10000.0) / dim))
    out = ref.new_zeros(length, dim)
    out[:, 0::2] = torch.sin(p * f)
    out[:, 1::2] = torch.cos(p * f[:out[:, 1::2].shape[1]])
    return out[None]


class Compact(nn.Module):
    def __init__(self, dim, tokens, heads, dropout):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(1, tokens, dim) * 0.02)
        self.attention = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 2 * dim), nn.GELU(),
                                nn.Linear(2 * dim, dim))

    def forward(self, tokens, key_padding_mask=None):
        if tokens.shape[1] == 0:
            raise ValueError("An observed modality must contain valid tokens")
        q = self.queries.expand(tokens.shape[0], -1, -1)
        z = q + self.attention(q, tokens, tokens, key_padding_mask=key_padding_mask, need_weights=False)[0]
        return self.norm(z + self.ff(z))


class ModalityEncoder(nn.Module):
    def __init__(self, modality, cfg, *, with_compact=True):
        super().__init__()
        self.modality = (modality,) if isinstance(modality, str) else tuple(modality)
        self.cfg = cfg
        d = cfg.dim
        if "image" in modality:
            # ViT patch embedding：每个 P×P RGB patch 线性映射为一个 D 维 token。
            self.img_encoder = nn.Sequential(nn.Linear(3 * cfg.image_patch ** 2, d),
                                            nn.LayerNorm(d)
                                            )
        if "ecg" in modality:
            self.patch_size = cfg.ecg_patch
            width = self.patch_size * cfg.ecg_channels
            self.ecg_encoder = nn.Sequential(nn.Linear(width, d),
                                            nn.LayerNorm(d)
                                            )
        if "time_series" in modality:
            width = cfg.ts_features
            self.ts_encoder = nn.Sequential(nn.Linear(width, d),
                                            nn.LayerNorm(d)
                                            )
        if "text" in modality:
            self.txt_encoder = nn.Sequential(nn.Linear(cfg.text_dim, d),
                                            nn.LayerNorm(d)
                                            )

        self.norm = nn.LayerNorm(d)
        # Keep registered compressor parameters for existing model and optimizer checkpoints.
        if with_compact:
            self.compact = Compact(d, cfg.compact_tokens, cfg.heads, cfg.dropout)

    def _image_tokens(self, x, mask):
        """Raw images [N,L,H,W,C] -> overlapping RGB patch tokens [N,L,S_patch,D].

        Raw images mask has shape [N,L].
        """

        weight = self.img_encoder[0].weight
        x = x.to(device=weight.device, dtype=weight.dtype, non_blocking=True)
        mask = mask.to(device=weight.device, non_blocking=True)
        x = x / 255.0
        patch, step = self.cfg.image_patch, self.cfg.image_step
        h, w = x.shape[2:4]
        x = F.pad(x, (0, 0, 0, padded_length(w, patch, step) - w, 0, padded_length(h, patch, step) - h))
        rows, cols = patch_count(h, patch, step), patch_count(w, patch, step)
        # [N,L,rows,cols,C,P,P] -> [N,L,rows*cols,C*P*P].
        tokens = x.unfold(2, patch, step).unfold(3, patch, step)
        tokens = tokens.flatten(4).flatten(2, 3)
        tokens = self.img_encoder(tokens)
        row_pe = positions(rows, self.cfg.dim, tokens)[0][:, None]
        col_pe = positions(cols, self.cfg.dim, tokens)[0][None]
        spatial_pe = (row_pe + col_pe).reshape(1, 1, rows * cols, self.cfg.dim)
        return tokens + spatial_pe * mask[..., None, None]

    def _ecg_tokens(self, x, mask):
        """Raw ECG [B,N,L,C] -> patch tokens [B,N,S,D] and mask [B,N,S].

        Input mask [B,N], [B,N,L] or [B,N,L,C].
        """
        device = self.ecg_encoder[0].weight.device
        dtype = self.ecg_encoder[0].weight.dtype
        x = x.to(device=device, dtype=dtype, non_blocking=True)
        mask = mask.to(device=device, dtype=torch.bool, non_blocking=True)
        if mask.ndim == 2:
            mask = mask[..., None, None]
        elif mask.ndim == 3:
            mask = mask[..., None]
        mask = mask.expand_as(x)

        length = x.shape[-2]
        patch, step = self.cfg.ecg_patch, self.cfg.ecg_step
        if length == 0:
            shape = (*x.shape[:2], 0)
            return x.new_empty((*shape, self.cfg.dim)), mask.new_empty(shape)
        padding = padded_length(length, patch, step) - length
        x = F.pad(torch.where(mask, x, 0), (0, 0, 0, padding))
        mask = F.pad(mask, (0, 0, 0, padding))

        # Both unfolds produce [N,L,S,C,P], preserving the existing C/P order.
        patches = x.unfold(-2, patch, step).flatten(-2)
        patch_mask = mask.unfold(-2, patch, step).flatten(-2).any(dim=-1, keepdim=True)
        tokens = self.ecg_encoder(patches)
        tokens = tokens + positions(tokens.shape[-2], self.cfg.dim, tokens) * patch_mask
        return tokens, patch_mask.squeeze(-1)

    def _sequence_tokens(self, block, encoder):
        weight = encoder[0].weight
        values = block["data"].to(device=weight.device, dtype=weight.dtype, non_blocking=True)
        valid = block.get("valid", block["mask"]).to(device=weight.device, dtype=torch.bool, non_blocking=True)
        if valid.ndim == 2:
            valid = valid[..., None].expand(values.shape[:-1])
        values = torch.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
        return encoder(values).masked_fill(~valid[..., None], 0), valid

    def forward(self, batch):
        """Return per-modality tokens [B,N,S,D], masks [B,N,S] and times [B,N]."""
        device = self.norm.weight.device
        embeddings, masks = {}, {}
        if "image" in self.modality:
            block = batch["image"]
            images = block["data"]
            records = block.get("valid", block["mask"]).to(device=device, dtype=torch.bool, non_blocking=True)
            embeddings["image"] = self._image_tokens(images, records)
            masks["image"] = records[..., None].expand(embeddings["image"].shape[:-1])
            if "height" in block and "width" in block:
                patch, step = self.cfg.image_patch, self.cfg.image_step
                rows, cols = (torch.arange(patch_count(size, patch, step), device=device)
                              for size in images.shape[2:4])
                height, width = (patch_count(block[key].to(device, non_blocking=True), patch, step)
                                 for key in ("height", "width"))
                inside = (rows < height[..., None])[..., :, None] & (cols < width[..., None])[..., None, :]
                masks["image"] = records[..., None] & inside.flatten(2)

        if "ecg" in self.modality:
            block = batch["ecg"]
            valid = block.get("feature_valid", block.get("valid", block["mask"]))
            embeddings["ecg"], masks["ecg"] = self._ecg_tokens(block["data"], valid)

        if "time_series" in self.modality:
            embeddings["time_series"], masks["time_series"] = self._sequence_tokens(
                batch["time_series"], self.ts_encoder)

        if "text" in self.modality:
            embeddings["text"], masks["text"] = self._sequence_tokens(batch["text"], self.txt_encoder)

        collected_at = {name: batch[name]["collected_at"].to(device=device, non_blocking=True)
                        for name in self.modality}
        return embeddings, masks, collected_at
