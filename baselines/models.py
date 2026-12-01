"""Use the two repository fusion models with world_model native encoders."""
import importlib
from types import SimpleNamespace

import torch
from torch import nn

from world_model_v1.config import ModelConfig
from .encoders import NativeEncoders
from .data import MODALITIES


class StaticBaseline(nn.Module):
    def __init__(self, name, config, device="cpu", *, image_size=128):
        super().__init__()
        self.name = name
        self.cfg = ModelConfig(**config["encoder"])
        self.encoders = NativeEncoders(self.cfg, image_size, config.get("record_lengths"))
        lengths = tuple(self.encoders.lengths[name] for name in MODALITIES)
        d, modalities = self.cfg.dim, len(MODALITIES)
        cfg = config[name]
        if name == "flexmoe":
            if cfg["experts"] < 15:
                raise ValueError("Four-modality Flex routing needs at least 15 experts")
            FlexMoE = importlib.import_module("baselines.Flex-MoE.models").FlexMoE
            self.fusion = FlexMoE(modalities, 0, lengths, d, 2, cfg["layers"], 1, cfg["experts"],
                                  1, cfg["top_k"], self.cfg.heads, self.cfg.dropout)
            self.missing_bank = nn.ParameterList([nn.Parameter(torch.randn(15, length, d) * .02)
                                                 for length in lengths])
        elif name == "fusemoe":
            module = importlib.import_module("baselines.FuseMoE.src.core.module")
            args = SimpleNamespace(cross_method="moe", tt_max=max(lengths), embed_dim=d, modality_lengths=lengths,
                                   num_of_experts=[cfg["experts"]], hidden_size=cfg["expert_hidden"],
                                   top_k=[cfg["top_k"]], router_type="joint", num_modalities=modalities,
                                   gating_function=["laplace"])
            self.fusion = module.TransformerCrossEncoder(args, d, self.cfg.heads, cfg["layers"], device,
                attn_dropout=self.cfg.dropout, relu_dropout=self.cfg.dropout,
                res_dropout=self.cfg.dropout, embed_dropout=self.cfg.dropout,
                q_seq_len_1=max(lengths), num_modalities=modalities)
            self.head = nn.Sequential(nn.Linear(4*d, d), nn.ReLU(), nn.Dropout(self.cfg.dropout), nn.Linear(d, 2))
        else:
            raise ValueError(f"Unknown baseline {name}")

    def forward(self, batch):
        z, valid = self.encoders(batch)
        device = z[0].device
        observed = batch["observed"].to(device, non_blocking=True)
        masks = [mask | ~observed[:, i, None] for i, mask in enumerate(valid)]
        if self.name == "flexmoe":
            patterns = batch["patterns"].to(device, non_blocking=True)
            z = [torch.where(observed[:, i, None, None], value, missing[patterns])
                 for i, (value, missing) in enumerate(zip(z, self.missing_bank))]
            logits = self.fusion(*z, expert_indices=patterns, token_masks=masks)
            auxiliary = self.fusion.gate_loss()
        else:
            fused, auxiliary = self.fusion([v.transpose(0, 1) for v in z], MODALITIES, token_masks=masks)
            pooled = [v.masked_fill(~mask.T[..., None], 0).sum(0) / mask.sum(1, keepdim=True)
                      for v, mask in zip(fused, masks)]
            logits = self.head(torch.cat(pooled, dim=-1))
        return logits, auxiliary
