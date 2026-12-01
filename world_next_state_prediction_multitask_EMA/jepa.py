"""Longitudinal state encoding and EMA-target joint prediction of states and stay outcomes."""
import copy
import math

import torch
from torch import nn
from torch.nn import functional as F

from .config import LossConfig, ModelConfig
from .encoders import ModalityEncoder
from .imputer import Imputer, Time2Vec
from .patient_state import PatientStateTransformer


JOINT_CHECKPOINT_KIND = "longitudinal_joint_time_conditioned_ema_v1"


def distance(a, b):
    return (F.normalize(a, dim=-1) - F.normalize(b, dim=-1)).square().mean()


class LongitudeWorld(nn.Module):
    """Encode, align, and impute modalities before reading states with a Transformer."""

    def __init__(self, cfg=None):
        super().__init__()
        self.cfg = cfg or ModelConfig()
        self.encoders = ModalityEncoder(modality=self.cfg.modalities, cfg=self.cfg)
        self.imputer = Imputer(self.cfg)
        self.backbone = PatientStateTransformer(self.cfg)

    def align_modalities(self, encodings, batch):
        """Align CLS summaries and pack each time's real tokens into its evidence row."""
        times = batch["state_times"]
        windows, steps = times.shape
        events, modalities = windows * steps, len(self.cfg.modalities)
        owners = batch["window_index"][0]
        lengths = owners.new_zeros(events)
        placements = []
        for m, name in enumerate(self.cfg.modalities):
            if name not in encodings:
                continue
            encoded = encodings[name]
            window, step, record, slot = batch[name]["record_placement"].unbind()
            event = window * steps + step
            record = encoded.record_index[owners[window], record]
            width = encoded.tokens.shape[1]
            offset = lengths[event] + slot * width
            lengths.index_add_(0, event, event.new_full(event.shape, width))
            placements.append((m, encoded, event, record, offset))

        ref = next(iter(encodings.values())).cls if encodings else self.imputer.modality
        device = ref.device
        states = ref.new_zeros(events, modalities, self.cfg.dim)
        counts = torch.zeros(events, modalities, device=device, dtype=torch.long)
        clocks = torch.full((events, modalities), -torch.inf, device=device, dtype=times.dtype)
        width = max(1, int(lengths.max())) if events else 1
        evidence = ref.new_zeros(events, width, self.cfg.dim)
        evidence_mask = torch.zeros(events, width, device=device, dtype=torch.bool)
        for m, encoded, event, record, offset in placements:
            event, record, offset = (index.to(device, non_blocking=True) for index in (event, record, offset))
            valid = encoded.valid[record]
            present = valid.any(dim=1)
            clock = encoded.collected_at[record].to(dtype=clocks.dtype)
            states[:, m].index_add_(0, event, encoded.cls[record].masked_fill(~present[:, None], 0))
            counts[:, m].index_add_(0, event, present.long())
            clocks[:, m].scatter_reduce_(0, event, clock.masked_fill(~present, -torch.inf), reduce="amax")

            column = offset[:, None] + torch.arange(valid.shape[1], device=device)
            tokens = self.imputer.tag_tokens(encoded.tokens[record], clock.masked_fill(~present, 0), m)
            evidence[event[:, None], column] = tokens.masked_fill(~valid[..., None], 0)
            evidence_mask[event[:, None], column] = valid

        # Same-time records share a modality state. Every valid content token
        # from those records remains available as cross-attention evidence.
        observed = counts > 0
        states = states / counts.clamp_min(1).to(dtype=states.dtype)[..., None]
        clocks = clocks.masked_fill(~observed, 0)
        return (states.unflatten(0, (windows, steps)), observed.unflatten(0, (windows, steps)),
                clocks.unflatten(0, (windows, steps)), evidence, evidence_mask)

    def encode_with_times(self, batch):
        aligned = self.align_modalities(self.encoders(batch), batch)
        device = aligned[0].device
        times = batch["state_times"].to(device, non_blocking=True)
        time_mask = batch["time_mask"].to(device, non_blocking=True)
        filled = self.imputer(*aligned, times, time_mask)
        return self.backbone(filled, time_mask), times, time_mask

    def forward(self, batch):
        """Return [windows, steps, dim] patient states."""
        return self.encode_with_times(batch)[0]


class NextStatePredictor(nn.Module):
    def __init__(self, dim, time_scale_hours):
        super().__init__()
        self.time_embedding = Time2Vec(dim, time_scale_hours)
        self.mlp = nn.Sequential(nn.LayerNorm(2 * dim), nn.Linear(2 * dim, 2 * dim),
                                 nn.GELU(), nn.Linear(2 * dim, dim))

    def forward(self, states, elapsed_hours):
        """Forecast a state at the requested offset in hours."""
        time = self.time_embedding(elapsed_hours).to(dtype=states.dtype)
        prediction = self.mlp(torch.cat((states, time), dim=-1))
        return torch.where(elapsed_hours[..., None] == 0, states, prediction)


class WorldModelJEPA(nn.Module):
    """Train a student longitudinal backbone against an EMA target world and per-stay task head."""

    def __init__(self, cfg=None, loss_cfg=None, *, num_labels=1):
        super().__init__()
        self.world = LongitudeWorld(cfg)
        self.target_world = copy.deepcopy(self.world)
        self.target_world.requires_grad_(False)
        self.target_world.eval()
        self.cfg = self.world.cfg
        self.loss_cfg = loss_cfg or LossConfig(objective="joint", task=1.0)
        dim = self.cfg.dim
        self.next_state_head = NextStatePredictor(dim, self.cfg.time_scale_hours)
        self.classification_head = nn.Linear(dim, num_labels)

    def train(self, mode=True):
        super().train(mode)
        self.target_world.eval()
        return self

    def trainable_parameters(self):
        return [param for param in self.parameters() if param.requires_grad]

    def ema_momentum(self, step=0, total_steps=1):
        if self.cfg.ema_schedule != "cosine":
            return self.cfg.ema_decay
        progress = min(max(step, 0) / max(total_steps, 1), 1.0)
        return self.cfg.ema_end - (self.cfg.ema_end - self.cfg.ema_decay) * 0.5 * (1.0 + math.cos(math.pi * progress))

    @torch.no_grad()
    def update_target(self, decay=None):
        if decay is None:
            decay = self.cfg.ema_decay
        target_params = list(self.target_world.parameters())
        student_params = list(self.world.parameters())
        if target_params:
            torch._foreach_lerp_(target_params, student_params, 1.0 - decay)
        for target_buf, student_buf in zip(self.target_world.buffers(), self.world.buffers()):
            target_buf.copy_(student_buf)
        return decay

    def forward(self, batch):
        states, times, _ = self.world.encode_with_times(batch)
        patient, stay = batch["window_index"].to(states.device, non_blocking=True).unbind()
        prediction_window, target_step = batch["prediction_index"].to(states.device, non_blocking=True).unbind()
        if len(target_step):
            # The preceding causal student state only reads observations before the target.
            target_time = times[prediction_window, target_step]
            elapsed = target_time - times[prediction_window, target_step - 1]
            prediction = self.next_state_head(states[prediction_window, target_step - 1], elapsed)
            with torch.no_grad():
                target_states, _, _ = self.target_world.encode_with_times(batch)
                target = target_states[prediction_window, target_step].detach()
            cosine = F.cosine_similarity(prediction.float(), target.float(), dim=-1)
            prediction_sum = (1 - cosine).sum()
        else:
            target_time = times.new_empty(0)
            elapsed = times.new_empty(0)
            prediction = states.new_empty(0, self.cfg.dim)
            prediction_sum = states.new_zeros((), dtype=torch.float32)

        stay_indices = batch["stay_state_indices"].to(states.device, non_blocking=True)
        label_mask = stay_indices >= 0
        window = torch.arange(len(patient), device=states.device)
        selected = F.pad(states, (0, 0, 1, 0))[window, stay_indices[patient, stay] + 1]
        label_time = batch["label_time"].to(states.device, non_blocking=True)
        cutoff_elapsed = label_time[patient, stay].masked_fill(~label_mask[patient, stay], 0)
        cutoff_states = self.next_state_head(selected, cutoff_elapsed)
        scores = self.classification_head(cutoff_states).squeeze(-1)
        logits = scores.new_zeros((*stay_indices.shape, *scores.shape[1:])).index_put((patient, stay), scores)
        labels = batch["stay_labels"].to(states.device, non_blocking=True)
        valid = label_mask.unsqueeze(-1) if scores.ndim > 1 else label_mask
        bce = F.binary_cross_entropy_with_logits(logits.float(), labels.masked_fill(~valid, 0), reduction="none")
        task_sum = bce.masked_fill(~valid, 0).sum() / self.classification_head.out_features

        counts = torch.stack((stay_indices.new_tensor(len(target_step)), label_mask.sum()))
        sums = torch.stack((prediction_sum, task_sum))
        prediction_loss, task_loss = sums / counts.clamp_min(1)
        loss = self.loss_cfg.prediction * prediction_loss + self.loss_cfg.task * task_loss
        return dict(loss=loss, losses=dict(prediction=prediction_loss, task=task_loss), sums=sums, counts=counts,
                    next_states=prediction, next_state_patient=patient[prediction_window],
                    next_state_stay=stay[prediction_window],
                    next_state_target_time=target_time, next_state_elapsed_hours=elapsed, cutoff_states=cutoff_states,
                    logits=logits, labels=labels,
                    stay_mask=label_mask, label_mask=label_mask, stay_state_indices=stay_indices, label_time=label_time)
