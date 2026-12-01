"""MIMIC modality dictionaries with timestamps, masks and padded tensor batches."""
import hashlib
import json
import math
import os
import pickle
import tempfile
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, RandomSampler
from tqdm import tqdm


from world_model_v1.batching import MODALITIES, collate_modalities
from world_model_v1.history import collate_history, HistoryCollator, observation_times_and_mask
from world_model_v1.structures import Event, Observation, StepOutput, Trajectory, WorldState


IHM_HOURS = 48
IHM_INDEX_VERSION = 1



class IHMIndexCache:
    """Cache only eligibility and identities, invalidated by source file stats."""
    def __init__(self, path=None):
        self.path = Path(path) if path is not None else None
        self.entries = {}
        self.dirty = False
        if self.path is not None and self.path.exists():
            try:
                saved = json.loads(self.path.read_text())
                if (isinstance(saved, dict) and saved.get("version") == IHM_INDEX_VERSION and saved.get("hours") == IHM_HOURS
                        and isinstance(saved.get("entries"), dict)):
                    self.entries = saved["entries"]
            except (OSError, ValueError, TypeError):
                pass  # An incomplete/old cache is rebuilt from the original files.

    def inspect(self, path, expected=None, *, full_trajectory=False):
        path = Path(path).absolute()
        stat = path.stat()
        signature = [stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]
        entry = self.entries.get(str(path))
        eligibility_key = "eligible_full_trajectory" if full_trajectory else "eligible"
        matches_source = (isinstance(entry, dict) and entry.get("signature") == signature
                          and isinstance(entry.get("metadata"), dict)
                          and all(k in entry["metadata"] for k in ("patient_id", "stay_id", "split")))
        if not matches_source or not isinstance(entry.get(eligibility_key), bool):
            with path.open("rb") as handle:
                sample = pickle.load(handle)
            entry = dict(entry) if matches_source else {}
            entry["signature"] = signature
            entry["metadata"] = {k: sample[k] for k in ("patient_id", "stay_id", "split")}
            entry[eligibility_key] = _ihm_window(sample, full_trajectory=full_trajectory) is not None
            self.entries[str(path)] = entry
            self.dirty = True
        if expected is not None:
            for name in ("patient_id", "stay_id", "split"):
                if str(entry["metadata"][name]) != str(expected[name]):
                    raise ValueError(f"Manifest/sample {name} mismatch")
        return dict(entry, eligible=entry[eligibility_key])

    def save(self):
        if self.path is None or not self.dirty:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile("w", dir=self.path.parent, prefix=self.path.name + ".",
                                         suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(dict(version=IHM_INDEX_VERSION, hours=IHM_HOURS, entries=self.entries), stream)
        try:
            os.replace(temporary, self.path)
        finally:
            temporary.unlink(missing_ok=True)
        self.dirty = False


def _ordered_map(function, items, workers):
    """Bound concurrent pickle reads and keep the original manifest order."""
    if workers <= 1:
        yield from map(function, items)
        return
    iterator = iter(items)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = deque()
        for _ in range(2 * workers):
            item = next(iterator, None)
            if item is None:
                break
            pending.append(pool.submit(function, item))
        while pending:
            yield pending.popleft().result()
            item = next(iterator, None)
            if item is not None:
                pending.append(pool.submit(function, item))


def _tensor_view(array, dtype=None, *, copy=False):
    """Share read-only model inputs with NumPy, copying only unsupported buffers."""
    array = np.asarray(array, dtype=dtype)
    if copy or not array.flags.writeable or any(stride < 0 for stride in array.strides):
        array = array.copy()
    return torch.from_numpy(array)


def _ihm_window(sample, *, full_trajectory=False):
    """Find episodes with 48 hourly bins and the optional IHM cutoff.

    The last ICU episode is the target; earlier episodes are historical context.
    Timestamp span and temporal padding are checked separately from measurements.
    """
    block = sample["time_series"]
    data = np.asarray(block["data"])
    if len(data) == 0:
        return None
    if data.ndim != 3:
        raise ValueError("Time-series data must have shape [episodes,hours,features]")
    starts = [np.datetime64(t) for t in block["start_time"]]
    ends = [np.datetime64(t) for t in block["end_time"]]
    if len(starts) != len(data) or len(ends) != len(data):
        raise ValueError("Time-series episode timestamps do not match data")
    if any(np.isnat(t) for t in (*starts, *ends)):
        raise ValueError("Invalid time-series timestamp")
    target = max(range(len(starts)), key=lambda i: (starts[i], i))
    cutoff = None
    if not full_trajectory:
        cutoff = np.datetime64(sample["cutoff_time"])
        if np.isnat(cutoff):
            raise ValueError("Invalid prediction cutoff")
        cutoff = min(cutoff, starts[target] + np.timedelta64(IHM_HOURS, "h"))
    step_ends = np.asarray(block["step_end_hours"], dtype=float)
    step_mask = np.asarray(block["step_mask"], dtype=bool)
    feature_mask = np.asarray(block["feature_mask"], dtype=bool)
    if step_mask.shape != data.shape[:2] or feature_mask.shape != data.shape:
        raise ValueError("Time-series masks do not match data")
    if step_ends.shape != (data.shape[1],):
        raise ValueError("Time-series step endpoints do not match data")
    if data.shape[1] < IHM_HOURS:
        return None
    if not np.allclose(step_ends[:IHM_HOURS], np.arange(1, IHM_HOURS + 1), rtol=0, atol=1e-6):
        raise ValueError("IHM time series must use consecutive hourly bins")
    retained = []
    for i, (start, end) in enumerate(zip(starts, ends)):
        duration = hours(end if cutoff is None else min(end, cutoff), start)
        valid_endpoints = step_ends[step_mask[i]]
        if (duration >= IHM_HOURS - 1e-6 and len(valid_endpoints)
                and valid_endpoints.max() >= IHM_HOURS - 1e-6):
            retained.append(i)
    # A full historical episode cannot rescue a short target admission.
    if target not in retained:
        return None
    return retained, cutoff, target


def _select_records(block, indices):
    # Most existing samples already satisfy the cutoff: reuse their large image,
    # text and ECG arrays instead of allocating duplicate full-size stacks.
    if indices == list(range(len(block["data"]))):
        return dict(block)
    selected = dict(block)
    for key in ("data", "feature_mask", "step_mask", "value_mask", "attention_mask",
                "start_time", "end_time", "collected_at", "available_at", "time", "date"):
        if key in block:
            value = block[key]
            selected[key] = value[indices] if isinstance(value, np.ndarray) else [value[i] for i in indices]
    return selected


def _cxr_timeline_records(sample, timeline_dir):
    path = timeline_dir / sample["split"] / f'{sample["patient_id"]}.json'
    timeline = json.loads(path.read_text())
    # Match the order used by the stay exporter before indexing either array.
    records = {
        name: sorted((r for r in timeline["records"]
                      if r["modality"] == name and r["time"] <= sample["cutoff_time"]),
                     key=lambda r: (r["time"], r["record_id"]))
        for name in ("image", "text")
    }
    for name, rows in records.items():
        block = sample[name]
        if len(rows) != len(block["data"]) or [r["time"] for r in rows] != list(block["time"]):
            raise ValueError(f"CXR timeline order differs from the {name} array for stay {sample['stay_id']}")
    return records


def _keep_frontal_cxr(samples, timeline_dir):
    # The latest export contains the image and report prefixes from earlier stays.
    latest = max(samples, key=lambda sample: sample["cutoff_time"])
    records = _cxr_timeline_records(latest, timeline_dir)

    images = records["image"]
    first_frontal = {}
    for index, image in enumerate(images):
        if (image.get("view_position") or "").strip().upper() in ("AP", "PA"):
            first_frontal.setdefault(image["time"], index)
    image_indices = list(first_frontal.values())
    image_end, _, image_release = _record_timestamps(latest["image"], "image")
    image_ready = np.maximum(image_end, image_release)
    _, _, report_ready = _record_timestamps(latest["text"], "text")
    study_at_image_time = {image_ready[i]: images[i]["study_id"] for i in image_indices}
    selected_studies = {images[i]["study_id"] for i in image_indices}
    competing_studies = {r["study_id"] for r in images if r["time"] in first_frontal}
    replaced_studies = competing_studies - selected_studies
    report_indices = {}
    for index, (report, when) in enumerate(zip(records["text"], report_ready)):
        study = report["study_id"]
        if study not in replaced_studies and study_at_image_time.get(when, study) == study:
            report_indices.setdefault(study, index)

    selected = {"image": image_indices, "text": list(report_indices.values())}
    for sample in samples:
        missing = dict(sample.get("modality_mask", {}))
        for name, indices in selected.items():
            keep = indices if sample is latest else []
            sample[name] = _select_records(sample[name], keep)
            missing[name] = int(not keep)
        sample["modality_mask"] = missing


def _record_timestamps(block, name):
    """Return collection end, record start and causal release for each record."""
    point = block.get("time", block.get("collected_at", ()))
    if name == "image":
        end = block.get("collected_at", point)
        start = release = block.get("available_at", point)
    else:
        start = block.get("start_time", block.get("collected_at", point))
        end = block.get("end_time", block.get("collected_at", block.get("time", start)))
        fallback = block.get("time", end) if name == "text" else end
        release = block.get("available_at", fallback)
    end, start, release = (np.asarray(t, dtype="datetime64[us]") for t in (end, start, release))
    if any(t.shape != (len(block["data"]),) for t in (end, start, release)):
        raise ValueError(f"{name}: timestamps must match the number of records")
    if name != "image":
        release = np.maximum(end, release)
    return end, start, release


def prepare_ihm_sample(sample, *, full_trajectory=False):
    """Keep 48 hours per eligible stay and optionally apply the IHM cutoff."""
    window = _ihm_window(sample, full_trajectory=full_trajectory)
    if window is None:
        return None
    for name in ("image", "text", "ecg", "time_series"):
        missing = sample.get("modality_mask", {}).get(name)
        if missing is not None and bool(missing) != (len(sample[name]["data"]) == 0):
            raise ValueError(f"{name}: modality mask disagrees with real records")
    indices, cutoff, target = window
    result = dict(sample)
    time_series = _select_records(sample["time_series"], indices)
    for key in ("data", "feature_mask", "step_mask"):
        time_series[key] = time_series[key][:, :IHM_HOURS]
    time_series["step_end_hours"] = np.asarray(time_series["step_end_hours"])[:IHM_HOURS].copy()
    time_series["end_time"] = [str(np.datetime64(start) + np.timedelta64(IHM_HOURS, "h"))
                               for start in time_series["start_time"]]
    result["time_series"] = time_series
    target_position = indices.index(target)
    result["target_window_start"] = time_series["start_time"][target_position]
    result["target_window_end"] = time_series["end_time"][target_position]
    if cutoff is not None:
        result["cutoff_time"] = str(cutoff)
        time_series["cutoff_time"] = str(cutoff)
        for name in ("image", "text", "ecg"):
            block = sample[name]
            _, _, release = _record_timestamps(block, name)
            if np.isnat(release).any():
                raise ValueError(f"Invalid {name} availability timestamp")
            keep = np.flatnonzero(release <= cutoff).tolist()
            result[name] = _select_records(block, keep)
    if "modality_mask" in sample:
        result["modality_mask"] = {name: int(len(result[name]["data"]) == 0)
                                   for name in ("image", "text", "ecg", "time_series")}
    return result


def _load_sample(row):
    # Trusted local pickle only; one sample at a time, without retaining arrays.
    with open(row["path"], "rb") as handle:
        sample = pickle.load(handle)
    for name in ("patient_id", "stay_id", "split"):
        if str(sample[name]) != str(row[name]):
            raise ValueError(f"Manifest/sample {name} mismatch")
    return sample


def filter_ihm_manifest(rows, limit=None, progress=False, desc="Filter IHM 48h",
                        *, index_cache=None, workers=0, full_trajectory=False):
    """Remove short stays before batching, including when reusing a manifest."""
    validate_patient_splits(rows)
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    kept, counts = [], {s: 0 for s in ("train", "val", "test")}
    cache = IHMIndexCache(index_cache)

    def inspect(row):
        entry = cache.inspect(row["path"], expected=row, full_trajectory=full_trajectory)
        return row, entry["eligible"]

    candidates = (row for row in rows if limit is None or counts[row["split"]] < limit)
    try:
        with closing(_ordered_map(inspect, candidates, workers)) as indexed:
            for row, eligible in tqdm(indexed, total=len(rows) if limit is None else None,
                                      desc=desc, unit="sample", dynamic_ncols=True,
                                      mininterval=1.0, disable=not progress):
                if eligible and (limit is None or counts[row["split"]] < limit):
                    kept.append(row)
                    counts[row["split"]] += 1
    finally:
        cache.save()
    return kept


def hours(value, origin):
    # np.datetime64 supports MIMIC timestamps with 1-6 fractional second digits.
    result = float((np.datetime64(value) - origin) / np.timedelta64(1, "h"))
    if not math.isfinite(result):
        raise ValueError("Invalid timestamp")
    return result


def sample_to_trajectory(sample, image_size=256, *, ihm=True, copy_arrays=True,
                         include_labels=True):
    """Adapt IHM data after the 48h policy; short target stays return None.

    ihm=False retains the general event adapter for non-IHM synthetic examples.
    """
    tensor = partial(_tensor_view, copy=copy_arrays)
    if str(sample.get("schema_version")) != "2.0":
        raise ValueError("Expected preprocessed schema_version 2.0")
    if ihm:
        sample = prepare_ihm_sample(sample)
        if sample is None:
            return None
    origin = np.datetime64(sample["start_time"])
    cutoff = hours(sample["cutoff_time"], origin)
    grouped = {}

    def add(name, obs):
        if obs.available_at < -1e-6 or obs.available_at > cutoff + 1e-6:
            raise ValueError(f"{name} observation outside the sample's cutoff")
        t = max(0.0, obs.available_at)
        grouped.setdefault(t, {}).setdefault(name, []).append(obs)

    for name in ("image", "text", "ecg", "time_series"):
        block = sample[name]
        data = np.asarray(block["data"])
        if name != "time_series":
            collected_times, _, release_times = _record_timestamps(block, name)

        for i in range(len(data)):
            uid = f"{name}:{i}"
            if name == "time_series":
                start = hours(block["start_time"][i], origin)
                end = hours(block["end_time"][i], origin)
                feature_mask = np.asarray(block["feature_mask"][i], dtype=bool)
                step_mask = np.asarray(block["step_mask"][i], dtype=bool)
                step_ends = block["step_end_hours"]
                for j, step_end in enumerate(step_ends):
                    valid = step_mask[j:j+1]
                    mask = feature_mask[j:j+1] & valid[:, None]
                    if not mask.any():
                        continue
                    # Release each hourly bin independently at its endpoint.
                    # Missing hours retain their gaps on the patient timeline.
                    when = min(start + float(step_end), end)
                    if when > cutoff + 1e-6:
                        raise ValueError("Time-series bin exceeds prediction cutoff")
                    x = tensor(data[i, j:j+1])
                    mask = tensor(mask)
                    add(name, Observation(x, when, when, f"{uid}:{j}", tensor(valid), mask))
                continue
            collected = hours(collected_times[i], origin)
            available = hours(release_times[i], origin)
            x = tensor(data[i])
            valid, feature_valid = None, None
            if name == "image":
                if image_size is not None:
                    x = F.interpolate(x[None].float() / 255.0, size=(image_size, image_size),
                                      mode="bilinear", align_corners=False)[0]
            elif name == "text":
                valid = tensor(block["attention_mask"][i], dtype=bool)
                if not valid.any():
                    raise ValueError("Real text record has no valid tokens")
            else:
                feature_valid = tensor(block["value_mask"][i], dtype=bool)
                valid = tensor(block["step_mask"][i], dtype=bool)
                if not (feature_valid & valid[:, None]).any():
                    raise ValueError("Real ECG record has no valid samples")
            if collected > available + 1e-6:
                raise ValueError("Collection must not be later than availability")
            add(name, Observation(x, collected, available, uid, valid, feature_valid))
    last_observation = max(grouped, default=None)
    # Retain the actual cutoff even when there have been no recent measurements.
    grouped.setdefault(cutoff, {})
    events = tuple(Event(t, {m: tuple(v) for m, v in observations.items()})
                   for t, observations in sorted(grouped.items()))
    label = sample.get("label") if include_labels else None
    label_time = None
    if ihm and label is not None and last_observation is not None:
        label_time = hours(sample["target_window_end"], origin) - last_observation
    return Trajectory(str(sample["patient_id"]), str(sample["stay_id"]), events,
                      None if label is None else float(label), cutoff, label_time=label_time)


def sample_to_modalities(sample, image_size=256, *, include_labels=True, copy_arrays=True,
                         full_trajectory=False, origin=None):
    """Keep timestamps [T] alongside data [T,L,F] or images [T,H,W,C].

    For sequences, available_at and collected_at mark the start and end on
    the sample's shared clock in hours. Text and ECG carry a separate release
    time when release follows collection.
    IHM label_time measures hours from the last valid observation to the
    end of the target ICU window.
    """
    if str(sample.get("schema_version")) != "2.0":
        raise ValueError("Expected preprocessed schema_version 2.0")
    sample = prepare_ihm_sample(sample, full_trajectory=full_trajectory)
    if sample is None:
        return None
    tensor = partial(_tensor_view, copy=copy_arrays)
    origin = np.datetime64(sample["start_time"]) if origin is None else origin
    cutoff = None if full_trajectory else hours(sample["cutoff_time"], origin)
    label = sample.get("label") if include_labels else None
    result = dict(patient_id=str(sample["patient_id"]), stay_id=str(sample["stay_id"]),
                  cutoff=cutoff, label=None if label is None else float(label), label_time=None,
                  target_start_at=hours(sample["target_window_start"], origin),
                  target_cutoff_at=hours(sample["target_window_end"], origin))
    last_observation = -math.inf

    def timestamps(values):
        return torch.tensor([hours(t, origin) for t in values], dtype=torch.float64)

    for name in ("image", "time_series", "text", "ecg"):
        block = sample[name]
        x = tensor(block["data"])
        count = len(x)
        if name == "time_series":
            length = x.shape[1]
            values = x
            feature_valid = tensor(block["feature_mask"], dtype=bool) & torch.isfinite(values)
            step_valid = tensor(block["step_mask"], dtype=bool)
            feature_valid = feature_valid & step_valid[..., None]
            at = timestamps(block["start_time"])
            ct = timestamps(block["end_time"])
            output = dict(data=values, feature_valid=feature_valid, valid=feature_valid.any(dim=-1),
                record_id=torch.arange(count * length).reshape(count, length),
                position=torch.arange(length).expand(count, -1))
        else:
            end, start, release = _record_timestamps(block, name)
            ct = timestamps(end)
            at = timestamps(start)
            ready = at if name == "image" else timestamps(release)
            reversed_interval = ct > at + 1e-6 if name == "image" else at > ct + 1e-6
            if (reversed_interval.any() or (ready < -1e-6).any()
                    or (cutoff is not None and (ready > cutoff + 1e-6).any())):
                raise ValueError("Observation not yet available or invalid collection timestamp")
            if name == "image":
                if x.ndim != 4 or x.shape[1] != 3:
                    raise ValueError("Images must have shape [N,3,H,W]")
                if image_size is not None:
                    if count:
                        values = x.float() / 255.0 if x.dtype == torch.uint8 else x.float()
                        values = F.interpolate(values, size=(image_size, image_size), mode="bilinear", align_corners=False)
                    else:
                        values = torch.empty(0, 3, image_size, image_size)
                else:
                    values = x
                values = values.permute(0, 2, 3, 1)  # [N,H,W,C]，保留原始像素结构。
                output = dict(data=values, valid=torch.ones(count, dtype=torch.bool),
                    record_id=torch.arange(count), position=torch.zeros(count, dtype=torch.long),
                    height=torch.full((count,), values.shape[1], dtype=torch.long),
                    width=torch.full((count,), values.shape[2], dtype=torch.long))
            else:
                if x.ndim != 3:
                    raise ValueError(f"{name} must have shape [records,length,features]")
                length = x.shape[1]
                values = x
                valid = tensor(block["attention_mask"] if name == "text" else block["step_mask"], dtype=bool)
                output = dict(data=values, valid=valid,
                    record_id=torch.arange(count)[:, None].expand(-1, length),
                    position=torch.arange(length).expand(count, -1))
                if (ready > ct).any():
                    output["release_at"] = ready
                if name == "ecg":
                    feature_valid = tensor(block["value_mask"], dtype=bool) & torch.isfinite(values)
                    output["feature_valid"] = feature_valid & valid[..., None]
                    output["valid"] = output["feature_valid"].any(dim=-1)
        output.update(available_at=at, collected_at=ct)
        if full_trajectory or label is not None:
            release, observed = observation_times_and_mask(name, output)
            times = release[observed]
            if times.numel():
                last_observation = max(last_observation, float(times.max()))
        result[name] = output
    if full_trajectory:
        result["cutoff"] = max(0.0, last_observation)
    if label is not None and math.isfinite(last_observation):
        result["label_time"] = hours(sample["target_window_end"], origin) - last_observation
    return result


def build_manifest(root, limit=None, progress=False, *, index_cache=None, workers=0,
                   full_trajectory=False):
    """Index eligible IHM samples, keeping at most limit valid stays per split.

    The first scan inspects actual temporal coverage and padding in each pickle.
    A reusable metadata cache skips payload reads for unchanged files.
    """
    root = Path(root)
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    rows = []
    cache = IHMIndexCache(index_cache)

    def inspect(path):
        return path, cache.inspect(path, full_trajectory=full_trajectory)

    try:
        for split in ("train", "val", "test"):
            paths = sorted((root / split).glob("*.pkl"))
            if not paths:
                raise ValueError(f"No samples found for {split}")
            kept = 0
            with closing(_ordered_map(inspect, paths, workers)) as indexed:
                for path, entry in tqdm(indexed, total=None if limit else len(paths), desc=f"Index {split}",
                                        unit="sample", dynamic_ncols=True, mininterval=1.0, disable=not progress):
                    if entry["metadata"]["split"] != split:
                        raise ValueError("Split directory and sample metadata disagree")
                    if not entry["eligible"]:
                        continue
                    rows.append(dict(path=str(path.absolute()), **entry["metadata"]))
                    kept += 1
                    if limit is not None and kept >= limit:
                        break
    finally:
        cache.save()
    validate_patient_splits(rows)
    return rows


def validate_patient_splits(rows):
    assigned = {}
    paths = set()
    for row in rows:
        pid, split = str(row["patient_id"]), row["split"]
        if row["path"] in paths:
            raise ValueError("Duplicate sample in manifest")
        paths.add(row["path"])
        if split not in ("train", "val", "test"):
            raise ValueError("Unknown split")
        if pid in assigned and assigned[pid] != split:
            raise ValueError("Patient appears in more than one split")
        assigned[pid] = split


class MIMICTrajectories(Dataset):
    def __init__(self, rows, split, image_size=256,
                 *, prevalidated=False, progress=False, index_cache=None, index_workers=0,
                 include_labels=True, require_target_pair=False, full_trajectory=False):
        validate_patient_splits(rows)
        self.rows = [r for r in rows if r["split"] == split]
        if not prevalidated:
            self.rows = filter_ihm_manifest(self.rows, progress=progress, desc=f"Load {split} 48h",
                                            index_cache=index_cache, workers=index_workers,
                                            full_trajectory=full_trajectory)
        self.image_size = image_size
        self.include_labels = include_labels
        self.require_target_pair = require_target_pair
        self.full_trajectory = full_trajectory
        if not self.rows:
            raise ValueError(f"Empty {split} split after requiring 48h IHM time series")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        # This freshly loaded sample is owned by the dataset call. Tensor inputs
        # may share its arrays because no caller can subsequently mutate them.
        sample = sample_to_modalities(_load_sample(row), self.image_size, copy_arrays=False,
                                      include_labels=self.include_labels, full_trajectory=self.full_trajectory)
        if sample is None:
            raise ValueError("IHM sample became shorter than 48h; rebuild the dataset index")
        if self.require_target_pair:
            observations = [observation_times_and_mask(name, sample[name])
                            for name in ("image", "time_series", "text", "ecg")]
            times = torch.cat([release[valid] for release, valid in observations])
            if times.unique().numel() < 2:
                return None
        return sample


def _record_fingerprint(block, index):
    digest = hashlib.blake2b(digest_size=16)
    valid = block["valid"][index].numpy()
    # A snapshot may pad the same text or ECG record to a different width.
    end = None
    if valid.ndim:
        present = np.flatnonzero(valid)
        end = int(present[-1]) + 1 if present.size else 0
    for key in ("data", "valid", "feature_valid"):
        if key in block:
            record = block[key][index].numpy()
            array = np.ascontiguousarray(record if end is None else record[:end])
            digest.update(str((array.shape, array.dtype)).encode())
            digest.update(array)
    return digest.digest()


def _merged_records(blocks, name):
    """Take the multiset union of observations repeated in stay snapshots."""
    if len(blocks) == 1:
        return blocks[0]
    clocks = [[tuple(times) for times in zip(block["available_at"].tolist(), block["collected_at"].tolist(),
                                            block.get("release_at", block["collected_at"]).tolist())]
              for block in blocks]
    shared = Counter(clock for clock_list in clocks for clock in set(clock_list))
    seen = Counter()
    sources = []
    for block, block_clocks in zip(blocks, clocks):
        counts = Counter()
        indices = []
        for index, clock in enumerate(block_clocks):
            if shared[clock] == 1:
                indices.append(index)
                continue
            identity = (clock, _record_fingerprint(block, index))
            counts[identity] += 1
            if counts[identity] > seen[identity]:
                indices.append(index)
        seen |= counts
        if indices:
            selection = slice(None) if len(indices) == len(block_clocks) else indices
            sources.append((block, selection, len(indices)))
    if not sources:
        return blocks[0]
    if len(sources) == 1 and isinstance(sources[0][1], slice):
        return sources[0][0]

    def concatenate(key, fallback=None):
        values = [block.get(key, block.get(fallback))[selection] for block, selection, _ in sources]
        shape = tuple(map(max, zip(*(value.shape[1:] for value in values))))
        out = values[0].new_zeros((sum(len(value) for value in values), *shape))
        start = 0
        for value in values:
            end = start + len(value)
            out[(slice(start, end), *(slice(0, size) for size in value.shape[1:]))] = value
            start = end
        return out

    merged = {key: concatenate(key) for key in ("data", "valid", "available_at", "collected_at")}
    count = len(merged["data"])
    if name == "image":
        merged.update(height=concatenate("height"), width=concatenate("width"),
                      record_id=torch.arange(count), position=torch.zeros(count, dtype=torch.long))
        return merged
    if name in ("time_series", "ecg"):
        merged["feature_valid"] = concatenate("feature_valid")
    if any("release_at" in block for block, _, _ in sources):
        merged["release_at"] = concatenate("release_at", "collected_at")
    length = merged["data"].shape[1]
    lengths = torch.cat([torch.full((size,), block["data"].shape[1], dtype=torch.long)
                         for block, _, size in sources])
    positions = torch.arange(length).expand(count, -1)
    record = torch.arange(count)[:, None]
    merged.update(sequence_lengths=lengths, position=positions,
                  record_id=record * length + positions if name == "time_series" else record.expand_as(positions))
    return merged


class MIMICPatientTrajectories(MIMICTrajectories):
    """One trajectory per patient with separate IHM targets for their labeled stays."""

    def __init__(self, rows, split, image_size=256, *, prevalidated=False, progress=False,
                 index_cache=None, index_workers=0, include_labels=True, image_timeline_dir=None):
        super().__init__(rows, split, image_size, prevalidated=prevalidated, progress=progress,
                         index_cache=index_cache, index_workers=index_workers, include_labels=include_labels,
                         full_trajectory=True)
        self.image_timeline_dir = Path(image_timeline_dir) if image_timeline_dir is not None else None
        groups = {}
        for row in self.rows:
            groups.setdefault(str(row["patient_id"]), []).append(row)
        self.patients = list(groups.values())

    def __len__(self):
        return len(self.patients)

    def __getitem__(self, index):
        raw = [_load_sample(row) for row in self.patients[index]]
        if self.image_timeline_dir is not None and any(len(sample["image"]["data"]) for sample in raw):
            _keep_frontal_cxr(raw, self.image_timeline_dir)
        origin = min(np.datetime64(sample["start_time"], "us") for sample in raw)
        samples = [sample_to_modalities(sample, self.image_size, include_labels=self.include_labels,
                                        copy_arrays=False, full_trajectory=True, origin=origin) for sample in raw]
        del raw
        if any(sample is None for sample in samples):
            raise ValueError("IHM sample became shorter than 48h; rebuild the dataset index")
        samples.sort(key=lambda sample: (sample["target_start_at"], sample["stay_id"]))
        targets = {}
        for sample in samples:
            stay = sample["stay_id"]
            target = (stay, sample["label"], sample["target_start_at"], sample["target_cutoff_at"])
            if stay in targets and target != targets[stay]:
                raise ValueError("Conflicting labels or cutoff times for a patient's stay")
            targets[stay] = target
        patient = dict(patient_id=samples[0]["patient_id"], stay_id=samples[-1]["stay_id"],
                       cutoff=max(sample["cutoff"] for sample in samples), stay_targets=tuple(targets.values()))
        for name in ("image", "time_series", "text", "ecg"):
            patient[name] = _merged_records([sample[name] for sample in samples], name)
        return patient


def collate_trajectories(batch, *, modalities=MODALITIES):
    # Legacy synthetic trajectories remain supported; real IHM datasets use dictionaries.
    values = [value for value in batch if value is not None]
    if not values or isinstance(values[0], dict):
        return collate_modalities(values, modalities)
    return values


def make_data_loader(dataset, *, batch_size=None, shuffle=False, generator=None,
                     worker_generator=None, workers=0, prefetch_factor=2, pin_memory=False,
                     history_config=None, history_seed=None, sampler=None, multiprocessing_context=None,
                     modalities=MODALITIES):
    """Prefetch patients and pad each modality to its independent batch maximum.

    Sampler and worker RNGs are separate so persistent workers do not change
    shuffle order after a checkpoint resume.
    history_config=(ModelConfig, LossConfig) builds HistoryBatch in CPU workers;
    history_seed fixes validation masks for the same patient batch.
    """
    if workers < 0 or prefetch_factor < 1:
        raise ValueError("workers must be nonnegative and prefetch_factor positive")
    if worker_generator is None:
        worker_generator = torch.Generator().manual_seed(0)
    if sampler is None and shuffle:
        sampler = RandomSampler(dataset, generator=generator)
    collator = (partial(collate_trajectories, modalities=modalities) if history_config is None
                else HistoryCollator(*history_config, seed=history_seed))
    options = dict(batch_size=1 if batch_size is None else batch_size, sampler=sampler, num_workers=workers,
                   collate_fn=collator,
                   generator=worker_generator, pin_memory=pin_memory)
    if workers:
        options.update(persistent_workers=True, prefetch_factor=prefetch_factor,
                       multiprocessing_context=multiprocessing_context)
    return DataLoader(dataset, **options)
