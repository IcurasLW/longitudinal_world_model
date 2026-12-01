"""Pad longitudinal records and their local sequences on separate axes."""
import random

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from .history import HistoryBatch, observation_times_and_mask


MODALITIES = ("image", "time_series", "text", "ecg")
HISTORY_STEPS = 24


def is_modality_batch(value):
    return isinstance(value, dict) and "batch_size" in value


def num_samples(value):
    if isinstance(value, HistoryBatch):
        return len(value)
    return value["batch_size"] if is_modality_batch(value) else len(value)


def _batch_provenance(batch):
    """Reduce timestamps in tensors; construct only small Python UID metadata."""
    result = [{} for _ in range(batch["batch_size"])]
    for name in MODALITIES:
        block = batch[name]
        if not block["valid"].numel():
            continue
        available, valid = observation_times_and_mask(name, block)
        valid = valid.flatten(1)
        collected = (available if name == "time_series" else block["collected_at"]).flatten(1)
        available = available.flatten(1)
        latest = collected.masked_fill(~valid, -torch.inf).amax(dim=1)
        last_available = available.masked_fill(~(valid & (collected == latest[:, None])), -torch.inf).amax(dim=1)
        arrival = available.masked_fill(~valid, -torch.inf).amax(dim=1)
        metadata = torch.stack((latest, last_available, arrival), dim=1).tolist()
        ids = block["record_id"].masked_fill(~block["valid"], -1)
        # Text/ECG IDs are constant within a record; do not copy waveform-length
        # ID arrays into Python merely to deduplicate repeated IDs.
        if name in ("text", "ecg"):
            ids = ids.amax(dim=-1)
        identifiers = ids.flatten(1).tolist()
        for row, (collected_at, available_at, last_arrival) in enumerate(metadata):
            if collected_at != -float("inf"):
                result[row][name] = dict(collected_at=collected_at, available_at=available_at,
                    last_arrival=last_arrival,
                    uids=frozenset(f"{name}:{i}" for i in set(identifiers[row]) if i >= 0))
    return result


def _pad(values, shape, padding_value=0):
    output = values[0].new_full((len(values), *shape), padding_value)
    for row, value in enumerate(values):
        output[(row, *(slice(0, n) for n in value.shape))] = value
    return output


def _record_clock(name, block):
    collected = block["collected_at"]
    release = block["available_at"] if name == "image" else block.get("release_at", collected)
    valid = block["valid"] if name == "image" else block["valid"].any(dim=-1)
    ready = torch.maximum(collected, release)
    return ready.masked_fill(~(valid & ready.isfinite()), torch.inf)


def _window_modality(name, blocks, clocks, boundaries, window, step, patient, time_index):
    """Find the records at each selected timestamp, preserving source order on ties."""
    clocks, order = pad_sequence(clocks, batch_first=True, padding_value=torch.inf).sort(dim=1, stable=True)
    offsets = torch.searchsorted(clocks, boundaries)
    first = offsets[patient, time_index]
    count = offsets[patient, time_index + 1] - first
    if name == "ecg":
        count.clamp_max_(1)
    # Expand only selected timestamps to their records. A tie keeps its original order.
    event = torch.arange(len(count)).repeat_interleave(count)
    slot = torch.arange(len(event)) - (count.cumsum(0) - count)[event]
    owner = patient[event]
    original = order[owner, first[event] + slot]
    used = torch.zeros_like(clocks, dtype=torch.bool)
    used[owner, original] = True
    selected = []
    for block, keep in zip(blocks, used):
        indices = keep.nonzero(as_tuple=True)[0]
        selected.append(block if len(indices) == len(block["data"]) else
                        {key: value.index_select(0, indices) for key, value in block.items()
                         if key not in ("record_id", "position")})
    out = _pad_modality(name, selected, include_positions=False)

    record = (used.long().cumsum(1) - 1)[owner, original]
    out.update(record_placement=torch.stack((window[event], step[event], record, slot)),
               records_per_step=int(count.max()) if count.numel() else 0)
    return out


def _collate_stay_windows(samples, batch, modalities, *, sample_prediction,
                          history_steps=HISTORY_STEPS, prediction_targets=1):
    """Build stay windows and sample prediction target steps inside one window per patient."""
    blocks = {name: [sample[name] for sample in samples] for name in modalities}
    clocks = {name: [_record_clock(name, block) for block in rows] for name, rows in blocks.items()}
    patient_times = [torch.cat(parts) for parts in zip(*clocks.values())]
    timeline = pad_sequence([t[t.isfinite()].unique() for t in patient_times],
                            batch_first=True, padding_value=torch.inf)

    starts, cutoffs = batch["stay_start_at"], batch["stay_cutoff_at"]
    labeled = batch["stay_label_mask"] & starts.isfinite() & cutoffs.isfinite()
    ordered_cutoffs, stay_order = cutoffs.masked_fill(~labeled, torch.inf).sort(dim=1, stable=True)
    patient, column = torch.where(ordered_cutoffs.isfinite())
    stay = stay_order[patient, column]
    stay_end = torch.searchsorted(timeline, ordered_cutoffs, right=True)[patient, column]
    stay_lengths = stay_end.clamp_max(history_steps)
    boundaries = F.pad(timeline, (0, 1), value=torch.inf)
    width = int(stay_lengths.max()) if stay_lengths.numel() else 0
    indices = (stay_end - stay_lengths)[:, None] + torch.arange(width)
    time_mask = indices < stay_end[:, None]
    times = boundaries[patient[:, None], indices.masked_fill(~time_mask, 0)].masked_fill(~time_mask, 0)

    stay_cutoffs = cutoffs[patient, stay]
    last = boundaries[patient, (stay_end - 1).clamp_min(0)]
    in_stay = (stay_end > 0) & (last >= starts[patient, stay])
    state_indices = torch.full_like(cutoffs, -1, dtype=torch.long)
    state_indices[patient, stay] = (stay_lengths - 1).masked_fill(~in_stay, -1)
    gaps = torch.full_like(cutoffs, torch.nan)
    gaps[patient, stay] = (stay_cutoffs - last).masked_fill(~in_stay, torch.nan)

    if sample_prediction:
        # All steps except step 0 are eligible targets, up to and including stay_cutoff.
        target_counts = torch.where(in_stay, (stay_lengths - 1).clamp_min(0), 0)
        eligible_windows = [[] for _ in samples]
        for win_idx, (pat_idx, count) in enumerate(zip(patient.tolist(), target_counts.tolist())):
            if count > 0:
                eligible_windows[pat_idx].append((win_idx, count))
        deterministic = samples[0].get("split") in ("val", "test")
        chosen_windows, chosen_steps = [], []
        for pat_idx, choices in enumerate(eligible_windows):
            if not choices:
                continue
            if deterministic:
                rng = random.Random(samples[pat_idx]["patient_id"])
                win_idx, count = choices[int(rng.random() * len(choices))]
                steps = sorted(rng.sample(range(1, count + 1), k=min(prediction_targets, count)))
            else:
                win_idx, count = choices[int(torch.randint(len(choices), (1,)).item())]
                steps = (torch.randperm(count)[:min(prediction_targets, count)].sort().values + 1).tolist()
            chosen_windows.extend([win_idx] * len(steps))
            chosen_steps.extend(steps)
        batch["prediction_index"] = torch.tensor([chosen_windows, chosen_steps], dtype=torch.long)

    batch.update(window_index=torch.stack((patient, stay)),
                 state_times=times, time_mask=time_mask, stay_state_indices=state_indices, label_time=gaps)
    window, step = torch.where(time_mask)
    owner, time_index = patient[window], indices[window, step]
    for name in modalities:
        batch[name] = _window_modality(name, blocks[name], clocks[name], boundaries, window, step, owner, time_index)
    return batch


def _pad_modality(name, blocks, *, include_positions=True):
    lengths = torch.tensor([len(block["data"]) for block in blocks], dtype=torch.long)
    longest = int(lengths.max())
    record_mask = torch.arange(longest)[None] < lengths[:, None]
    if name == "image":
        height = max(block["data"].shape[1] for block in blocks)
        width = max(block["data"].shape[2] for block in blocks)
        data = _pad([block["data"] for block in blocks], (longest, height, width, 3))
        out = dict(data=data, lengths=lengths, record_mask=record_mask, mask=record_mask)
        metadata_shape = (longest,)
    else:
        sequence_lengths = pad_sequence([block.get("sequence_lengths", torch.full(
            (len(block["data"]),), block["data"].shape[1], dtype=torch.long)) for block in blocks], batch_first=True)
        length = int(sequence_lengths.max()) if longest else 0
        features = blocks[0]["data"].shape[-1]
        metadata_shape = (longest, length)
        data = _pad([block["data"][:, :length] for block in blocks], (*metadata_shape, features))
        mask = record_mask[..., None] & (torch.arange(length)[None, None] < sequence_lengths[..., None])
        for row, block in enumerate(blocks):
            if "mask" in block:
                keep = block["mask"][:, :length]
                mask[row, :len(keep), :keep.shape[1]] &= keep
        out = dict(data=data, lengths=lengths, record_mask=record_mask, mask=mask,
                   sequence_lengths=sequence_lengths)
    for key in ("available_at", "collected_at"):
        out[key] = _pad([block[key] for block in blocks], (longest,))
    if any("release_at" in block for block in blocks):
        out["release_at"] = _pad([block.get("release_at", block["collected_at"])
                                  for block in blocks], (longest,))
    for key in (("valid", "record_id", "position") if include_positions else ("valid",)):
        values = [block[key] if name == "image" else block[key][:, :length] for block in blocks]
        out[key] = _pad(values, metadata_shape, padding_value=-1 if key == "record_id" else 0)
    out["valid"] &= out["mask"]
    if name in ("time_series", "ecg"):
        out["feature_valid"] = _pad([block["feature_valid"][:, :length] for block in blocks],
                                    (*metadata_shape, features)) & out["mask"][..., None]
    if name == "image":
        for key in ("height", "width"):
            out[key] = pad_sequence([block[key] for block in blocks], batch_first=True)
    return out


def collate_modalities(samples, modalities=MODALITIES, *, sample_prediction=True,
                       history_steps=HISTORY_STEPS, prediction_targets=1):
    """Pad native records per patient. Labeled patient trajectories also carry one window per stay."""
    samples = [sample for sample in samples if sample is not None]
    if not samples:
        return {}
    batch = dict(batch_size=len(samples), patient_id=[s["patient_id"] for s in samples],
                 stay_id=[s["stay_id"] for s in samples],
                 cutoff=torch.tensor([s["cutoff"] for s in samples], dtype=torch.float64))
    num_labels = samples[0].get("num_labels", 1)
    missing_label = (float("nan"),) * num_labels if num_labels > 1 else float("nan")
    for key, dtype, missing in (("label", torch.float32, missing_label), ("label_time", torch.float64, float("nan"))):
        values = [sample.get(key) for sample in samples]
        batch[key] = None if all(value is None for value in values) else torch.tensor(
            [missing if value is None else value for value in values], dtype=dtype)
    targets = [sample.get("stay_targets", ((sample["stay_id"], sample.get("label"), sample["target_start_at"],
                                            sample["target_cutoff_at"]),) if "target_start_at" in sample else ())
               for sample in samples]
    if any(targets):
        target_times = [torch.tensor([(start, cutoff) for _, _, start, cutoff in row],
                                     dtype=torch.float64).reshape(-1, 2) for row in targets]
        target_labels = [torch.tensor([missing_label if label is None else label for _, label, _, _ in row],
                                      dtype=torch.float32).reshape(len(row), num_labels) for row in targets]
        starts, cutoffs = pad_sequence(target_times, batch_first=True, padding_value=torch.nan).unbind(-1)
        labels = pad_sequence(target_labels, batch_first=True, padding_value=torch.nan)
        batch.update(stay_ids=[tuple(target[0] for target in row) for row in targets], stay_labels=labels.squeeze(-1),
                     stay_start_at=starts.contiguous(), stay_cutoff_at=cutoffs.contiguous(),
                     stay_label_mask=labels.isfinite().all(dim=-1))
    if "stay_targets" in samples[0]:
        return _collate_stay_windows(samples, batch, modalities, sample_prediction=sample_prediction,
                                     history_steps=history_steps, prediction_targets=prediction_targets)
    for name in MODALITIES:
        batch[name] = _pad_modality(name, [sample[name] for sample in samples])
    batch["provenance"] = _batch_provenance(batch)
    batch["modality_mask"] = torch.stack([~batch[name]["valid"].flatten(1).any(dim=1)
                                           for name in MODALITIES], dim=1)
    batch["timeline"] = _build_observation_timeline(batch)
    return batch


def move_batch(batch, device):
    """Transfer padded tensors while retaining small Python provenance metadata."""
    def move(value):
        if isinstance(value, torch.Tensor):
            return value.to(device, non_blocking=torch.device(device).type == "cuda")
        if isinstance(value, dict):
            return {key: move(item) for key, item in value.items()}
        return value
    return move(batch)


def observation_times(batch, row):
    observations = [observation_times_and_mask(name, batch[name]) for name in MODALITIES]
    times = [available[row, valid[row]].cpu() for available, valid in observations]
    return sorted(set(torch.cat(times).tolist()) | {float(batch["cutoff"][row])})


def _build_observation_timeline(batch):
    """CPU collate: sort event times once and cache per-modality eligibility.

    Text and ECG enter at their release times. Hourly times are derived from
    each stay's start and its local positions.
    """
    timestamps = [batch["cutoff"][:, None]]
    source = [torch.zeros_like(batch["cutoff"][:, None], dtype=torch.long)]
    real = [torch.zeros_like(batch["cutoff"][:, None], dtype=torch.bool)]
    for index, name in enumerate(MODALITIES):
        available, valid = observation_times_and_mask(name, batch[name])
        available, valid = available.flatten(1), valid.flatten(1)
        timestamps.append(available.masked_fill(~valid, torch.inf))
        source.append(torch.full_like(valid, index, dtype=torch.long))
        real.append(valid)
    times, order = torch.cat(timestamps, dim=1).sort(dim=1)
    real = torch.cat(real, dim=1).gather(1, order)
    source = torch.cat(source, dim=1).gather(1, order)
    first = torch.isfinite(times)
    first[:, 1:] &= times[:, 1:] != times[:, :-1]
    lengths = first.sum(dim=1)
    width = int(lengths.max())
    groups = (first.long().cumsum(dim=1) - 1).clamp_min(0)
    unique = torch.zeros_like(times).scatter_add(1, groups, torch.where(first, times, 0))[:, :width]
    flags = F.one_hot(source, num_classes=len(MODALITIES)) * real[..., None]
    eligible = flags.new_zeros(*order.shape, len(MODALITIES)).scatter_add(
        1, groups[..., None].expand_as(flags), flags)[:, :width] > 0
    mask = torch.arange(width, device=times.device)[None] < lengths[:, None]
    return dict(times=unique.masked_fill(~mask, torch.inf), present=eligible & mask[..., None], lengths=lengths)


def observation_timeline(batch, modalities=MODALITIES):
    """Read the CPU-collated timeline; only subset selection remains here."""
    timeline = batch.get("timeline")
    if timeline is None:  # Compatibility for manually constructed batches.
        timeline = _build_observation_timeline(batch)
    present = timeline["present"]
    if tuple(modalities) == MODALITIES:
        eligible = present.any(dim=-1)
    else:
        selected = torch.tensor([name in modalities for name in MODALITIES], device=present.device)
        eligible = (present & selected).any(dim=-1)
    return timeline["times"], eligible, timeline["lengths"]


def _gather_records(value, indices):
    shape = (*indices.shape, *value.shape[2:])
    index = indices.reshape(*indices.shape, *([1] * (value.ndim - 2))).expand(shape)
    return value.gather(1, index)


def select_times(batch, times, *, exact=False):
    """Batch-select and pack records with broadcast masks and gather/scatter.

    Slice before device transfer. Internal gaps retain their local positions;
    unselected values and timestamps are erased without per-patient tensor ops.
    """
    times = torch.as_tensor(times, dtype=batch["cutoff"].dtype, device=batch["cutoff"].device)
    size = batch["batch_size"]
    selected = dict(batch_size=size, patient_id=batch["patient_id"], stay_id=batch["stay_id"],
                    cutoff=times, label=None, label_time=None)
    for name in MODALITIES:
        block = batch[name]
        available, _ = observation_times_and_mask(name, block)
        until = times.reshape(size, *([1] * (available.ndim - 1)))
        chosen = (available == until) if exact else (available <= until)
        if chosen.ndim < block["mask"].ndim:
            chosen = chosen[..., None]
        chosen = chosen & block["mask"]
        records = chosen if name == "image" else chosen.any(dim=-1)
        counts = records.sum(dim=1)
        count = int(counts.max())
        ranks = records.long().cumsum(dim=1) - 1
        # Stable compaction: selected records scatter their source indices into
        # consecutive slots; all discarded records write to one unused slot.
        indices = torch.zeros(size, count + 1, dtype=torch.long, device=records.device)
        source = torch.arange(records.shape[1], device=records.device).expand_as(records)
        indices.scatter_(1, ranks.masked_fill(~records, count), source)
        indices = indices[:, :count]
        record_mask = torch.arange(count, device=records.device)[None] < counts[:, None]
        out = dict(lengths=counts, record_mask=record_mask)
        if name == "image":
            keep = record_mask
        else:
            positions = torch.arange(chosen.shape[-1], device=chosen.device) + 1
            native_lengths = (torch.where(chosen, positions, 0).amax(dim=-1) if chosen.shape[-1]
                              else torch.zeros_like(records, dtype=torch.long))
            sequence_lengths = _gather_records(native_lengths, indices).masked_fill(~record_mask, 0)
            length = int(sequence_lengths.max()) if count else 0
            keep = _gather_records(chosen[:, :, :length], indices) & record_mask[..., None]
            out["sequence_lengths"] = sequence_lengths
        out["mask"] = keep
        for key in ("available_at", "collected_at", "release_at"):
            if key in block:
                out[key] = _gather_records(block[key], indices).masked_fill(~record_mask, 0)
        if name == "time_series":
            end = out["available_at"] + out["sequence_lengths"]
            out["collected_at"] = torch.minimum(out["collected_at"], end)
        keys = ("data", "valid", "record_id", "position",
                *(("feature_valid",) if name in ("time_series", "ecg") else ()),
                *(("height", "width") if name == "image" else ()))
        for key in keys:
            value = block[key] if name == "image" else block[key][:, :, :length]
            value = _gather_records(value, indices)
            mask = record_mask if key == "position" else keep
            mask = mask.reshape(*mask.shape, *([1] * (value.ndim - mask.ndim)))
            out[key] = torch.where(mask, value, value.new_full((), -1 if key == "record_id" else 0))
        selected[name] = out
    selected["provenance"] = _batch_provenance(selected)
    selected["modality_mask"] = torch.stack([~selected[name]["valid"].flatten(1).any(dim=1)
                                              for name in MODALITIES], dim=1)
    return selected
