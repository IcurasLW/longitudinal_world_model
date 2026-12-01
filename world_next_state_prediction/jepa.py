"""Longitudinal state encoding and joint prediction of states and IHM outcomes."""
import torch
from torch import nn
from torch.nn import functional as F

from world_model_v1.config import LossConfig, ModelConfig
from world_model_v1.encoders import ModalityEncoder
from world_model_v1.imputer import Imputer
from world_model_v1.patient_state import PatientStateTransformer


JOINT_CHECKPOINT_KIND = "longitudinal_joint_v1"


def distance(a, b):
    return (F.normalize(a, dim=-1) - F.normalize(b, dim=-1)).square().mean()


class LongitudeWorld(nn.Module):
    """Encode, align, and impute modalities before reading states with a Transformer."""

    def __init__(self, cfg=None):
        super().__init__()
        self.cfg = cfg or ModelConfig()
        self.encoders = ModalityEncoder(modality=self.cfg.modalities, cfg=self.cfg)
        self.imputer = Imputer(self.cfg.dim, self.cfg.time_scale_hours)
        self.backbone = PatientStateTransformer(self.cfg)

    def align_modalities(self, embeddings, token_masks, batch):
        """Place encoded records at the [window, step, modality, token] slots chosen by the loader."""
        names = self.cfg.modalities
        ref = embeddings[names[0]]
        width = max(batch[name]["records_per_step"] * embeddings[name].shape[2] for name in names)
        shape = (*batch["state_times"].shape, len(names), width)
        aligned = ref.new_zeros((*shape, self.cfg.dim))
        observed = token_masks[names[0]].new_zeros(shape)
        patient = batch["window_index"][0].to(ref.device, non_blocking=True)
        for m, name in enumerate(names):
            block = batch[name]
            copies = block["records_per_step"]
            if not copies:
                continue
            x = embeddings[name]
            tokens = x.shape[2]
            window, step, record, slot = block["record_placement"].to(ref.device, non_blocking=True).unbind()
            owner = patient[window]
            valid = token_masks[name][owner, record]
            target = aligned[:, :, m, :copies * tokens].unflatten(2, (copies, tokens))
            target[window, step, slot] = x[owner, record].masked_fill(~valid[..., None], 0)
            mask = observed[:, :, m, :copies * tokens].unflatten(2, (copies, tokens))
            mask[window, step, slot] = valid
        return aligned, observed

    def encode_with_times(self, batch):
        tokens, masks, collected_at = self.encoders(batch)
        for name, clock in collected_at.items():
            tokens[name] = self.imputer.add_time_embedding(tokens[name], masks[name], clock)
        aligned, observed = self.align_modalities(tokens, masks, batch)
        times = batch["state_times"].to(aligned.device, non_blocking=True)
        time_mask = batch["time_mask"].to(aligned.device, non_blocking=True)
        filled, valid, _ = self.imputer(aligned, observed, time_mask)
        return self.backbone(filled, valid, observed, times, time_mask), times, time_mask

    def forward(self, batch):
        """Return [windows, steps, dim] patient states."""
        return self.encode_with_times(batch)[0]


class WorldModelJEPA(nn.Module):
    """Train a shared longitudinal backbone with next-state and per-stay IHM heads."""

    def __init__(self, cfg=None, loss_cfg=None):
        super().__init__()
        self.world = LongitudeWorld(cfg)
        self.cfg = self.world.cfg
        self.loss_cfg = loss_cfg or LossConfig(objective="joint", task=1.0)
        dim = self.cfg.dim
        self.next_state_head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 2 * dim),
                                             nn.GELU(), nn.Linear(2 * dim, dim))
        self.classification_head = nn.Linear(dim, 1)

    def forward(self, batch):
        states = self.world(batch)
        prediction = self.next_state_head(states[:, :-1])
        target = states[:, 1:].detach()
        pair_mask = batch["next_state_mask"].to(states.device, non_blocking=True)
        cosine = F.cosine_similarity(prediction.float(), target.float(), dim=-1)
        prediction_sum = (1 - cosine).masked_fill(~pair_mask, 0).sum()

        patient, stay = batch["window_index"].to(states.device, non_blocking=True).unbind()
        stay_indices = batch["stay_state_indices"].to(states.device, non_blocking=True)
        label_mask = stay_indices >= 0
        window = torch.arange(len(states), device=states.device)
        selected = F.pad(states, (0, 0, 1, 0))[window, stay_indices[patient, stay] + 1]
        scores = self.classification_head(selected).squeeze(-1)
        logits = scores.new_zeros(stay_indices.shape).index_put((patient, stay), scores)
        labels = batch["stay_labels"].to(states.device, non_blocking=True)
        label_time = batch["label_time"].to(states.device, non_blocking=True)
        bce = F.binary_cross_entropy_with_logits(logits.float(), labels.masked_fill(~label_mask, 0), reduction="none")
        task_sum = bce.masked_fill(~label_mask, 0).sum()

        counts = torch.stack((pair_mask.sum(), label_mask.sum()))
        sums = torch.stack((prediction_sum, task_sum))
        prediction_loss, task_loss = sums / counts.clamp_min(1)
        loss = self.loss_cfg.prediction * prediction_loss + self.loss_cfg.task * task_loss
        return dict(loss=loss, losses=dict(prediction=prediction_loss, task=task_loss), sums=sums, counts=counts,
                    next_states=prediction, next_state_mask=pair_mask, logits=logits, labels=labels,
                    stay_mask=label_mask, label_mask=label_mask, stay_state_indices=stay_indices, label_time=label_time)
