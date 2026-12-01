"""Load MIMIC patient trajectories and construct per-stay task windows."""
import hashlib
import json
import math
import os
import pickle
import tempfile
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import closing
from functools import partial
import multiprocessing
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import BatchSampler, DataLoader, Dataset, RandomSampler, SequentialSampler
from tqdm import tqdm

from .batching import HISTORY_STEPS, MODALITIES, collate_modalities
from .history import observation_times_and_mask
from .tasks import IHM


INDEX_VERSION = 1
PATIENT_CACHE_VERSION = 1


def _signature_matches(saved, current):
    return (isinstance(saved, list) and len(saved) >= 2
            and saved[0] == current[0] and saved[1] == current[1])


def _inspect_pickle_task(item):
    path_str, signature, task = item
    with open(path_str, "rb") as handle:
        sample = pickle.load(handle)
    metadata = {k: sample[k] for k in ("patient_id", "stay_id", "split")}
    eligible = _stay_window(sample, task) is not None
    return path_str, signature, metadata, eligible


def _stat_workers(workers):
    return min(max(workers * 2, 8), 32) if workers > 1 else workers


def _iter_pickle_misses(tasks, workers):
    """Unpickle cache misses in parallel across processes when safe, else threads."""
    if workers > 1 and len(tasks) >= 16 and not torch.cuda.is_initialized():
        try:
            ctx = multiprocessing.get_context("fork")
            try:
                pool = ProcessPoolExecutor(max_workers=workers, mp_context=ctx)
            except TypeError:
                pool = ProcessPoolExecutor(max_workers=workers)
            with pool:
                yield from pool.map(_inspect_pickle_task, tasks, chunksize=4)
            return
        except (OSError, PermissionError, ValueError):
            pass
    with closing(_ordered_map(_inspect_pickle_task, tasks, workers)) as indexed:
        yield from indexed


class StayIndexCache:
    """Cache only eligibility and identities, invalidated by source size and mtime."""
    def __init__(self, path=None, *, task=IHM):
        self.path = Path(path) if path is not None else None
        self.task = task
        self.entries = {}
        self.dirty = False
        if self.path is not None and self.path.exists():
            try:
                saved = json.loads(self.path.read_text())
                if (isinstance(saved, dict) and saved.get("version") == INDEX_VERSION
                        and saved.get("task", IHM.name) == task.name and saved.get("hours") == task.hours
                        and isinstance(saved.get("entries"), dict)):
                    self.entries = saved["entries"]
            except (OSError, ValueError, TypeError):
                pass  # An incomplete/old cache is rebuilt from the original files.

    def lookup(self, path_str, signature):
        entry = self.entries.get(path_str)
        eligibility_key = "eligible_full_trajectory"
        matches_source = (isinstance(entry, dict) and _signature_matches(entry.get("signature"), signature)
                          and isinstance(entry.get("metadata"), dict)
                          and all(k in entry["metadata"] for k in ("patient_id", "stay_id", "split")))
        if matches_source and isinstance(entry.get(eligibility_key), bool):
            return dict(entry, eligible=entry[eligibility_key])
        return None

    def store(self, path_str, signature, metadata, eligible):
        eligibility_key = "eligible_full_trajectory"
        entry = {
            "signature": signature,
            "metadata": metadata,
            eligibility_key: eligible,
        }
        self.entries[path_str] = entry
        self.dirty = True
        return dict(entry, eligible=eligible)

    def inspect(self, path, expected=None):
        path = Path(path).absolute()
        path_str = str(path)
        stat = path.stat()
        signature = [stat.st_size, stat.st_mtime_ns]
        cached = self.lookup(path_str, signature)
        if cached is not None:
            return cached
        _, _, metadata, eligible = _inspect_pickle_task((path_str, signature, self.task))
        return self.store(path_str, signature, metadata, eligible)

    def save(self):
        if self.path is None or not self.dirty:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile("w", dir=self.path.parent, prefix=self.path.name + ".",
                                             suffix=".tmp", delete=False) as stream:
                temporary = Path(stream.name)
                json.dump(dict(version=INDEX_VERSION, task=self.task.name, hours=self.task.hours,
                               entries=self.entries), stream)
            os.replace(temporary, self.path)
            temporary = None
        finally:
            if temporary is not None:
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


def _tensor_view(array, dtype=None):
    """Share read-only model inputs with NumPy, copying only unsupported buffers."""
    array = np.asarray(array, dtype=dtype)
    if not array.flags.writeable or any(stride < 0 for stride in array.strides):
        array = array.copy()
    return torch.from_numpy(array)


def _stay_window(sample, task):
    """Find eligible episodes and their cutoffs within the patient trajectory."""
    block = sample["time_series"]
    data = np.asarray(block["data"])
    if len(data) == 0:
        return None
    starts = [np.datetime64(t) for t in block["start_time"]]
    ends = [np.datetime64(t) for t in block["end_time"]]
    target = max(range(len(starts)), key=lambda i: (starts[i], i))
    step_ends = np.asarray(block["step_end_hours"], dtype=float)
    step_mask = np.asarray(block["step_mask"], dtype=bool)
    width = min(data.shape[1], task.hours)
    if width < task.hours and not task.allow_short_stays:
        return None
    retained = {}
    for i, (start, end) in enumerate(zip(starts, ends)):
        cutoff = start + np.timedelta64(task.hours, "h")
        if task.allow_short_stays:
            cutoff = min(cutoff, end)
        duration = hours(end, start)
        window_hours = hours(cutoff, start)
        valid_endpoints = step_ends[step_mask[i]]
        if (0 < window_hours <= duration + 1e-6 and len(valid_endpoints)
                and valid_endpoints.max() >= window_hours - 1e-6):
            retained[i] = cutoff
    if target not in retained:
        return None
    return retained, target


def _select_records(block, indices):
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
    return {
        name: sorted((r for r in timeline["records"]
                      if r["modality"] == name and r["time"] <= sample["cutoff_time"]),
                     key=lambda r: (r["time"], r["record_id"]))
        for name in ("image", "text")
    }


def _keep_frontal_cxr(samples, timeline_dir):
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
    if name != "image":
        release = np.maximum(end, release)
    return end, start, release


def _prepare_sample(sample, task):
    """Keep the selected task's observation window for each eligible stay."""
    window = _stay_window(sample, task)
    if window is None:
        return None
    cutoffs, target = window
    indices = list(cutoffs)
    result = dict(sample)
    time_series = _select_records(sample["time_series"], indices)
    for key in ("data", "feature_mask", "step_mask"):
        time_series[key] = time_series[key][:, :task.hours]
    time_series["step_end_hours"] = np.asarray(time_series["step_end_hours"])[:task.hours].copy()
    time_series["end_time"] = [str(cutoff) for cutoff in cutoffs.values()]
    result["time_series"] = time_series
    result["target_window_start"] = sample["time_series"]["start_time"][target]
    result["target_window_end"] = str(cutoffs[target])
    return result


def _load_sample(row):
    with open(row["path"], "rb") as handle:
        return pickle.load(handle)


def filter_manifest(rows, limit=None, progress=False, desc="Filter stays",
                    *, index_cache=None, workers=0, task=IHM):
    """Remove stays without the required observation coverage."""
    kept, counts = [], {s: 0 for s in ("train", "val", "test")}
    cache = StayIndexCache(index_cache, task=task)

    def inspect(row):
        entry = cache.inspect(row["path"], expected=row)
        return row, entry["eligible"]

    try:
        if limit is not None:
            candidates = (row for row in rows if counts[row["split"]] < limit)
            with closing(_ordered_map(inspect, candidates, workers)) as indexed:
                for row, eligible in tqdm(indexed, total=None, desc=desc, unit="sample",
                                          dynamic_ncols=True, mininterval=1.0, disable=not progress):
                    if eligible and counts[row["split"]] < limit:
                        kept.append(row)
                        counts[row["split"]] += 1
        else:
            def stat_row(row):
                path_str = str(Path(row["path"]).absolute())
                stat = os.stat(path_str)
                return row, path_str, [stat.st_size, stat.st_mtime_ns]

            results = [None] * len(rows)
            misses = []
            with tqdm(total=len(rows), desc=desc, unit="sample",
                      dynamic_ncols=True, mininterval=1.0, disable=not progress) as bar:
                with closing(_ordered_map(stat_row, rows, _stat_workers(workers))) as statted:
                    for idx, (row, path_str, signature) in enumerate(statted):
                        cached = cache.lookup(path_str, signature)
                        if cached is not None:
                            results[idx] = (row, cached["eligible"])
                            bar.update(1)
                        else:
                            misses.append((idx, row, path_str, signature))
                if misses:
                    miss_tasks = [(path_str, signature, task) for _, _, path_str, signature in misses]
                    for (idx, row, _, _), (path_str, signature, metadata, eligible) in zip(
                        misses, _iter_pickle_misses(miss_tasks, workers)
                    ):
                        cache.store(path_str, signature, metadata, eligible)
                        results[idx] = (row, eligible)
                        bar.update(1)
            kept = [row for row, eligible in results if eligible]
    finally:
        cache.save()
    return kept


def hours(value, origin):
    return float((np.datetime64(value) - origin) / np.timedelta64(1, "h"))


def sample_to_modalities(sample, image_size, *, origin, task=IHM):
    """Keep timestamps [T] alongside data [T,L,F] or images [T,H,W,C]."""
    sample = _prepare_sample(sample, task)
    if sample is None:
        return None
    label = sample.get("label")
    if label is not None:
        label = float(label) if task.num_labels == 1 else tuple(map(float, np.asarray(label).reshape(task.num_labels)))
    result = dict(patient_id=str(sample["patient_id"]), stay_id=str(sample["stay_id"]),
                  label=label, num_labels=task.num_labels,
                  target_start_at=hours(sample["target_window_start"], origin),
                  target_cutoff_at=hours(sample["target_window_end"], origin))
    last_observation = -math.inf

    def timestamps(values):
        return torch.tensor([hours(t, origin) for t in values], dtype=torch.float64)

    for name in MODALITIES:
        block = sample[name]
        x = _tensor_view(block["data"])
        count = len(x)
        if name == "time_series":
            length = x.shape[1]
            values = x
            feature_valid = _tensor_view(block["feature_mask"], dtype=bool) & torch.isfinite(values)
            step_valid = _tensor_view(block["step_mask"], dtype=bool)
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
            if name == "image":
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
                length = x.shape[1]
                values = x
                valid = _tensor_view(block["attention_mask"] if name == "text" else block["step_mask"], dtype=bool)
                output = dict(data=values, valid=valid,
                    record_id=torch.arange(count)[:, None].expand(-1, length),
                    position=torch.arange(length).expand(count, -1))
                if (ready > ct).any():
                    output["release_at"] = ready
                if name == "ecg":
                    feature_valid = _tensor_view(block["value_mask"], dtype=bool) & torch.isfinite(values)
                    output["feature_valid"] = feature_valid & valid[..., None]
                    output["valid"] = output["feature_valid"].any(dim=-1)
        output.update(available_at=at, collected_at=ct)
        release, observed = observation_times_and_mask(name, output)
        times = release[observed]
        if times.numel():
            last_observation = max(last_observation, float(times.max()))
        result[name] = output
    result["cutoff"] = max(0.0, last_observation)
    return result


def build_manifest(root, limit=None, progress=False, *, index_cache=None, workers=0, task=IHM):
    """Index eligible samples, keeping at most limit valid stays per split."""
    root = Path(root).absolute()
    rows = []
    cache = StayIndexCache(index_cache, task=task)

    def inspect(path):
        return path, cache.inspect(path)

    def scan_split(split_dir):
        try:
            with os.scandir(split_dir) as it:
                entries = [entry for entry in it if entry.name.endswith(".pkl")]
        except FileNotFoundError:
            return []
        entries.sort(key=lambda entry: entry.name)
        return entries

    try:
        for split in ("train", "val", "test"):
            split_dir = root / split
            entries = scan_split(split_dir)
            if limit is not None:
                paths = [Path(entry.path) for entry in entries]
                kept = 0
                with closing(_ordered_map(inspect, paths, workers)) as indexed:
                    for path, entry in tqdm(indexed, total=None, desc=f"Index {split}",
                                            unit="sample", dynamic_ncols=True, mininterval=1.0, disable=not progress):
                        if not entry["eligible"]:
                            continue
                        rows.append(dict(path=str(path.absolute()), **entry["metadata"]))
                        kept += 1
                        if kept >= limit:
                            break
                continue

            def stat_entry(dir_entry):
                stat = dir_entry.stat()
                return dir_entry.path, [stat.st_size, stat.st_mtime_ns]

            split_results = [None] * len(entries)
            misses = []
            with tqdm(total=len(entries), desc=f"Index {split}", unit="sample",
                      dynamic_ncols=True, mininterval=1.0, disable=not progress) as bar:
                with closing(_ordered_map(stat_entry, entries, _stat_workers(workers))) as statted:
                    for idx, (path_str, signature) in enumerate(statted):
                        cached = cache.lookup(path_str, signature)
                        if cached is not None:
                            split_results[idx] = (path_str, cached)
                            bar.update(1)
                        else:
                            misses.append((idx, path_str, signature))
                if misses:
                    miss_tasks = [(path_str, signature, task) for _, path_str, signature in misses]
                    for (idx, _, _), (path_str, signature, metadata, eligible) in zip(
                        misses, _iter_pickle_misses(miss_tasks, workers)
                    ):
                        entry = cache.store(path_str, signature, metadata, eligible)
                        split_results[idx] = (path_str, entry)
                        bar.update(1)

            for path_str, entry in split_results:
                if entry["eligible"]:
                    rows.append(dict(path=path_str, **entry["metadata"]))
            cache.save()
    finally:
        cache.save()
    return rows


def _record_fingerprint(block, index):
    digest = hashlib.blake2b(digest_size=16)
    valid = block["valid"][index].numpy()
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


class MIMICPatientTrajectories(Dataset):
    """One trajectory per patient with separate targets for their labeled stays."""

    def __init__(self, rows, split, image_size=256, *, prevalidated=False, progress=False,
                 index_cache=None, index_workers=0, image_timeline_dir=None,
                 patient_cache=None, modalities=MODALITIES, task=IHM, history_steps=HISTORY_STEPS):
        self.rows = [row for row in rows if row["split"] == split]
        if not prevalidated:
            self.rows = filter_manifest(self.rows, progress=progress, desc=f"Load {split} {task.name}",
                                        index_cache=index_cache, workers=index_workers, task=task)
        self.task = task
        self.image_size = image_size
        self.image_timeline_dir = Path(image_timeline_dir) if image_timeline_dir is not None else None
        self.patient_cache = Path(patient_cache) / split if patient_cache else None
        self.modalities = tuple(modalities)
        self.history_steps = history_steps
        self._file_specs = None
        groups = {}
        for row in self.rows:
            groups.setdefault(str(row["patient_id"]), []).append(row)
        self.patients = list(groups.values())

    def __len__(self):
        return len(self.patients)

    def __getitem__(self, index):
        rows = self.patients[index]
        if self.patient_cache is None:
            return self._read_patient(rows)
        path, _ = self._file_specs[index] if self._file_specs is not None else self._file_spec(rows)
        try:
            return torch.load(str(path), map_location="cpu", weights_only=True, mmap=True)
        except FileNotFoundError:
            patient = self._read_patient(rows)
            patient = _compact_patient(patient, self.modalities, self.history_steps)
            _save_patient(path, patient)
            return patient

    def _file_spec(self, rows):
        sources = [_file_signature(Path(row["path"])) for row in rows]
        size = sum(source[1] for source in sources)
        if self.patient_cache is None:
            return None, size
        timeline = None
        if self.image_timeline_dir is not None:
            path = self.image_timeline_dir / rows[0]["split"] / f'{rows[0]["patient_id"]}.json'
            try:
                timeline = _file_signature(path)
            except FileNotFoundError:
                timeline = str(path.absolute())
        key = (PATIENT_CACHE_VERSION, self.task.hours, self.history_steps, self.image_size, self.modalities,
               rows[0]["patient_id"], tuple(row["stay_id"] for row in rows), timeline, sources)
        if self.task != IHM:
            key += (self.task.name,)
        digest = hashlib.sha256(repr(key).encode()).hexdigest()
        path = self.patient_cache / digest[:2] / f"{digest}.pt"
        try:
            size = path.stat().st_size
        except FileNotFoundError:
            pass
        return path, size

    def patient_costs(self, workers=0):
        self._file_specs = list(_ordered_map(self._file_spec, self.patients, min(workers, 16)))
        return [size for _, size in self._file_specs]

    def prepare_cache(self, workers=0):
        """Build missing entries without constructing training batches."""
        self.patient_costs(workers)
        missing = [i for i, (path, _) in enumerate(self._file_specs) if not path.is_file()]
        with closing(_ordered_map(self.__getitem__, missing, min(workers, 8))) as prepared:
            for _ in tqdm(prepared, total=len(missing), desc=f"Prepare {self.patient_cache.name}", unit="patient"):
                pass

    def _read_patient(self, rows):
        raw = [_load_sample(row) for row in rows]
        if self.image_timeline_dir is not None and any(len(sample["image"]["data"]) for sample in raw):
            _keep_frontal_cxr(raw, self.image_timeline_dir)
        origin = min(np.datetime64(sample["start_time"], "us") for sample in raw)
        samples = [sample_to_modalities(sample, self.image_size, origin=origin, task=self.task) for sample in raw]
        del raw
        samples.sort(key=lambda sample: (sample["target_start_at"], sample["stay_id"]))
        targets = {
            sample["stay_id"]: (sample["stay_id"], sample["label"],
                                sample["target_start_at"], sample["target_cutoff_at"])
            for sample in samples
        }
        patient = dict(patient_id=samples[0]["patient_id"], stay_id=samples[-1]["stay_id"],
                       split=rows[0]["split"], cutoff=max(sample["cutoff"] for sample in samples),
                       stay_targets=tuple(targets.values()), num_labels=self.task.num_labels)
        for name in MODALITIES:
            patient[name] = _merged_records([sample[name] for sample in samples], name)
        return patient


def _file_signature(path):
    stat = path.stat()
    return str(path.absolute()), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _compact_patient(patient, modalities, history_steps=HISTORY_STEPS):
    """Keep the union of native records selected by the patient's stay windows."""
    batch = collate_modalities([patient], modalities, sample_prediction=False, history_steps=history_steps)
    fields = ("data", "valid", "mask", "available_at", "collected_at", "release_at",
              "sequence_lengths", "feature_valid", "height", "width")
    metadata = {key: value for key, value in patient.items() if key not in MODALITIES}
    records = {name: {key: batch[name][key][0] for key in fields if key in batch[name]} for name in modalities}
    return {**metadata, **records}


def _save_patient(path, patient):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.stem + ".", suffix=".tmp", delete=False) as handle:
        temporary = Path(handle.name)
        try:
            torch.save(patient, handle)
            handle.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


class _CostBatchSampler(BatchSampler):
    """Group patients of similar size and balance costs within each group."""

    def __init__(self, sampler, costs, batch_size, generator):
        super().__init__(sampler, batch_size, drop_last=False)
        self.costs = costs
        self.generator = generator

    def __iter__(self):
        order = list(self.sampler)
        size = self.batch_size
        full = len(order) // size * size
        pool_size = 16 * size
        band_size = 4 * size
        batches = []
        for start in range(0, full, pool_size):
            pool = sorted(order[start:min(full, start + pool_size)], key=self.costs.__getitem__)
            for offset in range(0, len(pool), band_size):
                band = pool[offset:offset + band_size]
                lanes = len(band) // size
                group = [[] for _ in range(lanes)]
                for index, patient in enumerate(band):
                    row, lane = divmod(index, lanes)
                    group[lane if row % 2 == 0 else lanes - 1 - lane].append(patient)
                batches.extend(group)
        for index in torch.randperm(len(batches), generator=self.generator).tolist():
            yield batches[index]
        if full < len(order):
            yield order[full:]


def make_data_loader(dataset, *, batch_size=None, shuffle=False, generator=None,
                     worker_generator=None, workers=0, prefetch_factor=2, pin_memory=False,
                     sampler=None, multiprocessing_context=None, modalities=MODALITIES,
                     bucket_batches=False, history_steps=None, prediction_targets=1):
    """Prefetch patients and pad each modality to its independent batch maximum."""
    if worker_generator is None:
        worker_generator = torch.Generator().manual_seed(0)
    if sampler is None and shuffle:
        sampler = RandomSampler(dataset, generator=generator)
    steps = getattr(dataset, "history_steps", HISTORY_STEPS) if history_steps is None else history_steps
    collator = partial(collate_modalities, modalities=modalities,
                       history_steps=steps, prediction_targets=prediction_targets)
    size = 1 if batch_size is None else batch_size
    options = dict(num_workers=workers, collate_fn=collator, generator=worker_generator, pin_memory=pin_memory)
    if bucket_batches:
        order = sampler if sampler is not None else SequentialSampler(dataset)
        options["batch_sampler"] = _CostBatchSampler(order, dataset.patient_costs(workers), size, generator)
    else:
        options.update(batch_size=size, sampler=sampler)
    if workers:
        options.update(persistent_workers=True, prefetch_factor=prefetch_factor,
                       multiprocessing_context=multiprocessing_context)
    return DataLoader(dataset, **options)
