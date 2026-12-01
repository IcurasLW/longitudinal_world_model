"""Encode each native modality record into a CLS state and contextualized tokens."""
import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from .patient_state import TransformerBlock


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


class EncodedRecords(NamedTuple):
    cls: torch.Tensor
    tokens: torch.Tensor
    valid: torch.Tensor
    collected_at: torch.Tensor
    record_index: torch.Tensor


class RecordTransformer(nn.Module):
    """Self-attention within each record, including its modality's learned CLS."""

    def __init__(self, cfg):
        super().__init__()
        self.cls_token = nn.Parameter(torch.randn(1, 1, cfg.dim) * 0.02)
        self.layers = nn.ModuleList(
            TransformerBlock(cfg, 4 * cfg.dim, cfg.dropout) for _ in range(cfg.encoder_layers)
        )
        self.norm = nn.LayerNorm(cfg.dim)

    def forward(self, tokens, valid):
        cls = self.cls_token.to(dtype=tokens.dtype).expand(len(tokens), -1, -1)
        encoded = torch.cat((cls, tokens), dim=1)
        allowed = F.pad(valid, (1, 0), value=True)[:, None, None, :]
        for layer in self.layers:
            encoded = layer(encoded, allowed)
        encoded = self.norm(encoded)
        return encoded[:, 0], encoded[:, 1:].masked_fill(~valid[..., None], 0)


def _select_records(tensor, indices):
    return tensor.to(indices.device, non_blocking=True).flatten(0, 1).index_select(0, indices)


class ModalityEncoder(nn.Module):
    def __init__(self, modality, cfg):
        super().__init__()
        names = (modality,) if isinstance(modality, str) else tuple(modality)
        self.cfg = cfg
        widths = dict(image=3 * cfg.image_patch ** 2, ecg=cfg.ecg_patch * cfg.ecg_channels,
                      time_series=cfg.ts_features, text=cfg.text_dim)
        self.projections = nn.ModuleDict({
            name: nn.Sequential(nn.Linear(widths[name], cfg.dim), nn.LayerNorm(cfg.dim)) for name in names
        })
        self.transformers = nn.ModuleDict({name: RecordTransformer(cfg) for name in names})

    def _image_tokens(self, x, valid, block, indices, project):
        """Raw images [N,H,W,C] -> overlapping RGB patch tokens [N,S,D]."""
        x = x / 255.0
        patch, step = self.cfg.image_patch, self.cfg.image_step
        h, w = x.shape[1:3]
        x = F.pad(x, (0, 0, 0, padded_length(w, patch, step) - w, 0, padded_length(h, patch, step) - h))
        rows, cols = patch_count(h, patch, step), patch_count(w, patch, step)
        patches = x.unfold(1, patch, step).unfold(2, patch, step).flatten(3).flatten(1, 2)
        tokens = project(patches)
        row_pe = positions(rows, self.cfg.dim, tokens)[0][:, None]
        col_pe = positions(cols, self.cfg.dim, tokens)[0][None]
        if "height" in block and "width" in block:
            height, width = (patch_count(_select_records(block[key], indices), patch, step)
                             for key in ("height", "width"))
            inside_rows = torch.arange(rows, device=x.device) < height[:, None]
            inside_cols = torch.arange(cols, device=x.device) < width[:, None]
            mask = valid[:, None] & (inside_rows[:, :, None] & inside_cols[:, None, :]).flatten(1)
        else:
            mask = valid[:, None].expand(-1, rows * cols)
        return tokens + (row_pe + col_pe).flatten(0, 1), mask

    def _ecg_tokens(self, x, mask, project):
        """Raw ECG [N,L,C] -> waveform patch tokens [N,S,D]."""
        mask = mask.reshape(*mask.shape, *([1] * (x.ndim - mask.ndim)))
        mask = mask.expand_as(x)
        length = x.shape[-2]
        patch, step = self.cfg.ecg_patch, self.cfg.ecg_step
        padding = padded_length(length, patch, step) - length
        x = F.pad(torch.where(mask, x, 0), (0, 0, 0, padding))
        mask = F.pad(mask, (0, 0, 0, padding))
        patches = x.unfold(-2, patch, step).flatten(-2)
        valid = mask.unfold(-2, patch, step).flatten(-2).any(dim=-1)
        tokens = project(patches)
        return tokens + positions(tokens.shape[1], self.cfg.dim, tokens), valid

    def forward(self, batch):
        """Encode each selected record once, including records shared by stay windows."""
        result = {}
        for name, project in self.projections.items():
            block = batch[name]
            raw_mask = block["valid"] if "valid" in block else block["mask"]
            records = block.get("record_mask")
            if records is None:
                records = raw_mask if raw_mask.ndim == 2 else raw_mask.flatten(2).any(dim=-1)
            indices = records.flatten().nonzero(as_tuple=True)[0]
            if not indices.numel():
                continue
            weight = project[0].weight
            indices = indices.to(weight.device, non_blocking=True)
            x = _select_records(block["data"], indices).to(dtype=weight.dtype)
            mask = _select_records(block.get("feature_valid", raw_mask) if name == "ecg" else raw_mask, indices)
            if name == "image":
                tokens, valid = self._image_tokens(x, mask, block, indices, project)
            elif name == "ecg":
                tokens, valid = self._ecg_tokens(x, mask, project)
            else:
                tokens = project(torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0))
                tokens = tokens + positions(tokens.shape[1], self.cfg.dim, tokens)
                valid = mask.reshape(len(x), -1).expand(tokens.shape[:2])
            cls, tokens = self.transformers[name](tokens, valid)
            clock = _select_records(block["collected_at"], indices)
            record_index = records.flatten().long().cumsum(0).reshape_as(records) - 1
            result[name] = EncodedRecords(cls, tokens, valid, clock, record_index)
        return result
