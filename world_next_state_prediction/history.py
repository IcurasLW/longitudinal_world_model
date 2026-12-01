"""CPU Event adapter and tensor-only recurrent-history containers.

Ragged Python records are traversed once at this boundary. Model/loss code uses
[B,T,M,K,D] tensors and never reconstructs per-patient WorldState objects.
"""
from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass, replace
import hashlib
import math

import torch

from world_model_v1.config import ModelConfig, LossConfig
from world_model_v1.encoders import padded_length, patch_count
from world_model_v1.structures import Event, Observation, Trajectory


@dataclass
class ModalityPlan:
    block: dict
    indices: torch.Tensor


@dataclass
class HistoryPlan:
    modalities: tuple
    present: torch.Tensor
    collected: torch.Tensor
    available: torch.Tensor


@dataclass
class HistoryBatch:
    times: torch.Tensor
    valid: torch.Tensor
    lengths: torch.Tensor
    visibility: torch.Tensor
    labels: torch.Tensor
    label_times: torch.Tensor
    teacher: HistoryPlan
    student: HistoryPlan
    rollout_rows: torch.Tensor
    rollout_events: torch.Tensor
    rollout_targets: torch.Tensor
    dynamics_counts: torch.Tensor
    dynamics_limits: tuple
    rollout_counts: torch.Tensor
    rollout_limits: tuple

    def __len__(self):
        return self.times.shape[0]

    def to(self, device, non_blocking=True):
        if self.times.device == torch.device(device):
            return self
        return _map_tensors(self, lambda tensor: tensor.to(device, non_blocking=non_blocking))

    def pin_memory(self):
        return _map_tensors(self, lambda tensor: tensor.pin_memory())


def _map_tensors(value, transform):
    """Device/pinning traversal only; no padding, indexing or mask construction."""
    if isinstance(value, torch.Tensor):
        return transform(value)
    if is_dataclass(value):
        return replace(value, **{field.name: _map_tensors(getattr(value, field.name), transform) for field in fields(value)})
    if isinstance(value, dict):
        return {key: _map_tensors(item, transform) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_map_tensors(item, transform) for item in value)
    return value


@dataclass
class TensorHistory:
    prior_patient: torch.Tensor
    prior_modalities: torch.Tensor
    patient: torch.Tensor
    modalities: torch.Tensor
    collected: torch.Tensor
    available: torch.Tensor
    encoded: torch.Tensor
    present: torch.Tensor
    balance: torch.Tensor


@dataclass
class TensorRollouts:
    patient: torch.Tensor
    modalities: torch.Tensor
    target_patient: torch.Tensor
    target_modalities: torch.Tensor
    encoded: torch.Tensor
    collected: torch.Tensor
    times: torch.Tensor
    present: torch.Tensor

    @classmethod
    def empty(cls, history, times):
        patient = history.patient.new_empty(0, *history.patient.shape[-2:])
        modalities = history.modalities.new_empty(0, *history.modalities.shape[-3:])
        return cls(patient, modalities, patient, modalities, modalities,
                   history.collected.new_empty(0, history.collected.shape[-1]), times.new_empty(0),
                   history.present.new_empty(0, history.present.shape[-1]))


class TensorPopulation(Mapping):
    """Dictionary-compatible population evidence, stored as one tensor bank."""
    def __init__(self, names, values, present):
        self.names, self.evidence, self.present = names, values.detach(), present

    def __getitem__(self, name):
        if name not in self.names:
            raise KeyError(name)
        index = self.names.index(name)
        return self.evidence[:, :, index][self.present[:, :, index]]

    def __iter__(self):
        return iter(self.names)

    def __len__(self):
        return len(self.names)


def _record_group_block(groups, name, model_cfg):
    """Pad raw observation groups on CPU; no Observation objects leave collate."""
    if not groups:
        return {}
    count, records = len(groups), max(map(len, groups))
    first = groups[0][0].value
    if first.device.type != "cpu":
        raise ValueError("History collate requires CPU observations")
    if name == "image":
        height = max(record.value.shape[1] for group in groups for record in group)
        width = max(record.value.shape[2] for group in groups for record in group)
        height = padded_length(height, model_cfg.image_patch, model_cfg.image_step)
        width = padded_length(width, model_cfg.image_patch, model_cfg.image_step)
        data = first.new_zeros(count, records, height, width, 3)
        shape = (count, records)
        block = dict(data=data, height=torch.zeros(shape, dtype=torch.long), width=torch.zeros(shape, dtype=torch.long))
    else:
        length = max(len(record.value) for group in groups for record in group)
        if name == "ecg":
            length = padded_length(length, model_cfg.ecg_patch, model_cfg.ecg_step)
        features = first.shape[-1]
        shape = (count, records, length)
        block = dict(data=first.new_zeros(*shape, features), position=torch.zeros(shape, dtype=torch.long))
        if name in ("time_series", "ecg"):
            block["feature_valid"] = torch.zeros(*shape, features, dtype=torch.bool)
    block.update(valid=torch.zeros(shape, dtype=torch.bool), mask=torch.zeros(shape, dtype=torch.bool))
    for row, group in enumerate(groups):
        for index, record in enumerate(group):
            x = record.value
            if x.device.type != "cpu":
                raise ValueError("History collate requires CPU observations")
            if name == "image":
                height, width = x.shape[1:]
                block["data"][row, index, :height, :width] = x.permute(1, 2, 0)
                block["height"][row, index], block["width"][row, index] = height, width
                slot = (row, index)
                valid = True
            else:
                slot = (row, index, slice(0, len(x)))
                block["data"][slot] = x
                block["position"][slot] = torch.arange(len(x))
                valid = torch.ones(len(x), dtype=torch.bool) if record.valid is None else record.valid.bool()
                if name in ("time_series", "ecg"):
                    feature = torch.isfinite(x) & valid[:, None]
                    if record.feature_valid is not None:
                        feature &= record.feature_valid.bool()
                    block["feature_valid"][slot] = feature
                    valid = feature.any(dim=-1)
                    block["data"][slot] = torch.where(feature, x, 0)
                else:
                    block["data"][slot] = torch.nan_to_num(torch.where(valid[:, None], x, 0))
            block["valid"][slot] = valid
            block["mask"][slot] = True
    if name == "image":
        patch, step = model_cfg.image_patch, model_cfg.image_step
        rows, cols = patch_count(block["data"].shape[2], patch, step), patch_count(block["data"].shape[3], patch, step)
        spatial = (torch.arange(rows)[None, None, :, None] < patch_count(block["height"], patch, step)[:, :, None, None])
        spatial = spatial & (torch.arange(cols)[None, None, None, :] < patch_count(block["width"], patch, step)[:, :, None, None])
        block["token_valid"] = (block["valid"][:, :, None, None] & spatial).flatten(2)
    elif name == "ecg":
        patch, step = model_cfg.ecg_patch, model_cfg.ecg_step
        feature = block["feature_valid"]
        sample = torch.arange(1, feature.shape[2] + 1)
        lengths = torch.where(feature.any(dim=-1), sample, 0).amax(dim=-1)
        token_valid = feature.unfold(2, patch, step).flatten(3).any(dim=-1)
        block["token_valid"] = token_valid & (torch.arange(token_valid.shape[2])
                                               < patch_count(lengths, patch, step)[..., None])
        block["token_position"] = torch.arange(block["token_valid"].shape[2]).expand_as(block["token_valid"])
    else:
        block["token_valid"] = block["valid"]
    return block


def _rollout_indices(times, lengths, valid, horizons):
    if not horizons:
        empty = torch.empty(0, dtype=torch.long)
        return empty, empty, empty
    queries = times[:, :, None] + times.new_tensor(horizons)[None, None]
    targets = torch.searchsorted(times, queries.flatten(1).contiguous()).reshape_as(queries)
    positions = torch.arange(times.shape[1])[None, :, None]
    targets = torch.maximum(targets, positions + 1)
    earlier = torch.ones(len(horizons), len(horizons), dtype=torch.bool).tril(-1)
    repeated = ((targets[..., :, None] == targets[..., None, :]) & earlier).any(dim=-1)
    rows, events, horizon = (valid[:, :, None] & (targets < lengths[:, None, None]) & ~repeated).nonzero(as_tuple=True)
    return rows, events, targets[rows, events, horizon]


def prepare_history_batch(trajectories, names, loss_cfg, visibility=None, generator=None, device="cpu", model_cfg=None):
    """CPU collate implementation: padding, visibility, UID and rollout indices."""
    if torch.device(device).type != "cpu":
        raise ValueError("Prepare HistoryBatch on CPU, then call batch.to(device)")
    model_cfg = model_cfg or ModelConfig()
    if not trajectories:
        raise ValueError("Empty batch")
    size, width, count = len(trajectories), max(len(t.events) for t in trajectories), len(names)
    times = torch.full((size, width), torch.inf, dtype=torch.float64)
    lengths = torch.tensor([len(t.events) for t in trajectories])
    valid = torch.arange(width)[None] < lengths[:, None]
    observed = torch.zeros(size, width, count, dtype=torch.bool)
    visible = torch.zeros_like(observed)
    labels = torch.full((size,), torch.nan)
    label_times = times.new_full((size,), torch.nan)
    if visibility is not None and len(visibility) != size:
        raise ValueError("Visibility must have one entry per trajectory")
    for row, trajectory in enumerate(trajectories):
        if trajectory.label is not None:
            if loss_cfg.task > 0 and trajectory.label not in (0, 1):
                raise ValueError("IHM label must be 0, 1, or None")
            labels[row] = trajectory.label
            if trajectory.label_time is not None:
                label_times[row] = trajectory.label_time
        if visibility is not None and len(visibility[row]) != len(trajectory.events):
            raise ValueError("Visibility must have one set per event")
        for step, event in enumerate(trajectory.events):
            times[row, step] = event.time
            if visibility is not None and set(visibility[row][step]) - set(event.observations):
                raise ValueError("Cannot expose a naturally absent modality")
            for name in event.observations:
                if name not in names:
                    raise ValueError(f"Unknown modality: {name}")
                index = names.index(name)
                observed[row, step, index] = True
                if visibility is not None:
                    visible[row, step, index] = name in visibility[row][step]
    if visibility is None:
        random_device = generator.device if generator is not None else "cpu"
        draws = torch.rand(size, width + 3, count, generator=generator, device=random_device).cpu()
        start = times[:, :1]
        end = times.gather(1, (lengths - 1)[:, None])
        block_start = start + draws[:, 2] * (end - start)
        in_block = (times[:, :, None] >= block_start[:, None]) & (times[:, :, None] < block_start[:, None] + loss_cfg.block_hours)
        visible = (observed & (draws[:, :1] >= loss_cfg.whole_modality_probability)
                   & ~((draws[:, 1:2] < loss_cfg.block_probability) & in_block)
                   & (draws[:, 3:] >= loss_cfg.hide_probability))
    def plan(keep):
        groups, indices = [[] for _ in names], [[] for _ in names]
        present = torch.zeros_like(observed)
        collected = torch.full(observed.shape, -torch.inf, dtype=torch.float64)
        available = torch.full_like(collected, -torch.inf)
        for row, trajectory in enumerate(trajectories):
            seen = set()
            for step, event in enumerate(trajectory.events):
                for name, records in event.observations.items():
                    index = names.index(name)
                    if not keep[row, step, index]:
                        continue
                    fresh = []
                    for record in records:
                        if (not math.isfinite(record.collected_at) or not math.isfinite(record.available_at)
                                or record.available_at > event.time + 1e-6 or record.collected_at > record.available_at + 1e-6):
                            raise ValueError("Observation not yet available or invalid collection timestamp")
                        if record.uid not in seen:
                            seen.add(record.uid)
                            fresh.append(record)
                    if not fresh:
                        continue
                    latest = max(record.collected_at for record in fresh)
                    newest = tuple(record for record in fresh if record.collected_at == latest)
                    coordinate = row * width + step
                    groups[index].append(tuple(fresh))
                    indices[index].append(coordinate)
                    present[row, step, index] = True
                    collected[row, step, index] = latest
                    available[row, step, index] = max(record.available_at for record in newest)
        modalities = tuple(ModalityPlan(_record_group_block(g, name, model_cfg), torch.tensor(i, dtype=torch.long))
                           for name, g, i in zip(names, groups, indices))
        return HistoryPlan(modalities, present, collected, available)

    teacher, student = plan(observed), plan(visible)
    rows, events, targets = _rollout_indices(times, lengths, valid, loss_cfg.rollout_horizons_hours)
    previous = torch.cat((torch.zeros(size, 1, dtype=times.dtype), times[:, :-1]), dim=1)
    elapsed = torch.where(valid, times - previous, 0)
    counts = (elapsed / model_cfg.dynamics_step_hours).ceil().long().clamp(1, model_cfg.dynamics_max_steps)
    rollout_counts = ((times[rows, targets] - times[rows, events]) / model_cfg.dynamics_step_hours).ceil().long().clamp(
        1, model_cfg.dynamics_max_steps)
    return HistoryBatch(times, valid, lengths, visible, labels, label_times, teacher, student, rows, events, targets,
                        counts, tuple(counts.amax(dim=0).tolist()), rollout_counts, tuple(rollout_counts.tolist()))


def observation_times_and_mask(name, block):
    """Read causal visibility times from record metadata and local positions."""
    available = block["available_at"]
    valid = block["valid"]
    if name == "time_series":
        return available[..., None] + (block["position"] + 1), valid
    if name != "image":
        release = block.get("release_at")
        if release is None:
            release = torch.maximum(available, block["collected_at"])
        return release, valid.any(dim=-1)
    return available, valid


def _history_trajectory(sample):
    """CPU compatibility adapter for native per-patient modality dictionaries."""
    if isinstance(sample, Trajectory):
        return sample
    grouped = {}
    for name in ("image", "time_series", "text", "ecg"):
        block = sample[name]
        release, present = observation_times_and_mask(name, block)
        if name == "time_series":
            for record, step in present.nonzero().tolist():
                when = float(release[record, step])
                observation = Observation(block["data"][record, step:step+1], when, when,
                    f'{name}:{int(block["record_id"][record, step])}',
                    block["valid"][record, step:step+1], block["feature_valid"][record, step:step+1])
                grouped.setdefault(when, {}).setdefault(name, []).append(observation)
            continue
        for record in present.nonzero(as_tuple=True)[0].tolist():
            when = float(release[record])
            collected = float(block["collected_at"][record])
            if name == "image":
                value = block["data"][record, :int(block["height"][record]), :int(block["width"][record])].permute(2, 0, 1)
                valid, feature = None, None
                uid = int(block["record_id"][record])
            else:
                value, valid = block["data"][record], block["valid"][record]
                feature = block["feature_valid"][record] if name == "ecg" else None
                uid = int(block["record_id"][record, 0])
            grouped.setdefault(when, {}).setdefault(name, []).append(Observation(value, collected, when, f"{name}:{uid}", valid, feature))
    cutoff = float(sample["cutoff"])
    grouped.setdefault(cutoff, {})
    events = tuple(Event(when, {name: tuple(records) for name, records in values.items()})
                   for when, values in sorted(grouped.items()))
    return Trajectory(str(sample["patient_id"]), str(sample["stay_id"]), events, sample["label"], cutoff,
                      label_time=sample.get("label_time"))


def collate_history(samples, model_cfg=None, loss_cfg=None, *, visibility=None, generator=None):
    """Public CPU collate: native samples or legacy trajectories -> tensors."""
    model_cfg, loss_cfg = model_cfg or ModelConfig(), loss_cfg or LossConfig(objective="masked_history")
    samples = [sample for sample in samples if sample is not None]
    if not samples:
        return {}
    trajectories = [_history_trajectory(sample) for sample in samples]
    return prepare_history_batch(trajectories, model_cfg.modalities, loss_cfg, visibility, generator, model_cfg=model_cfg)


@dataclass
class HistoryCollator:
    """Picklable worker collator; a fixed seed gives repeatable validation masks."""
    model_cfg: ModelConfig
    loss_cfg: LossConfig
    seed: int = None

    def __call__(self, samples):
        generator = None
        if self.seed is not None:
            identities = tuple((str(s.patient_id), str(s.stay_id)) if isinstance(s, Trajectory)
                               else (str(s["patient_id"]), str(s["stay_id"])) for s in samples if s is not None)
            digest = hashlib.sha256(repr((self.seed, identities)).encode()).digest()
            generator = torch.Generator().manual_seed(int.from_bytes(digest[:8], "little") % (2 ** 63))
        return collate_history(samples, self.model_cfg, self.loss_cfg, generator=generator)
