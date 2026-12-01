"""Use the current modality encoders on one record per stay and modality."""
import torch
from torch import nn

from world_model_v1.data import IHM_HOURS
from world_model_v1.encoders import ModalityEncoder, patch_count
from .data import MODALITIES


class NativeEncoders(nn.Module):
    def __init__(self, cfg, image_size=128, record_lengths=None):
        super().__init__()
        self.cfg = cfg
        record_lengths = record_lengths or {}
        # These defaults match the exported report and waveform shapes.
        self.lengths = {
            "time_series": IHM_HOURS,
            "image": patch_count(image_size, cfg.image_patch, cfg.image_step) ** 2,
            "text": record_lengths.get("text", 512),
            "ecg": patch_count(record_lengths.get("ecg", 5000), cfg.ecg_patch, cfg.ecg_step),
        }
        self.encoders = nn.ModuleDict({name: ModalityEncoder(name, cfg, with_compact=False) for name in MODALITIES})

    def forward(self, batch):
        result, valid_tokens = [], []
        batch_size = len(batch["labels"])
        for name, encoder in self.encoders.items():
            width = self.lengths[name]
            values = encoder.norm.weight.new_zeros(batch_size, width, self.cfg.dim)
            valid = torch.zeros(batch_size, width, dtype=torch.bool, device=values.device)
            if name in batch["blocks"]:
                block = batch["blocks"][name]
                tokens, masks, _ = encoder({name: block})
                tokens, mask = tokens[name][:, 0], masks[name][:, 0]
                length = tokens.size(1)
                if length > width:
                    raise ValueError(f"{name} produced {length} tokens, exceeding the configured record width {width}")
                rows = block["rows"].to(values.device, non_blocking=True)
                values[:, :length].index_copy_(0, rows, tokens.masked_fill(~mask[..., None], 0))
                valid[:, :length].index_copy_(0, rows, mask)
            result.append(values)
            valid_tokens.append(valid)
        return result, valid_tokens
