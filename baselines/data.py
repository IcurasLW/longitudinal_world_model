"""Build one static multimodal snapshot per labeled 48-hour ICU stay."""
from itertools import combinations
from pathlib import Path
import pickle

import numpy as np
import torch
from torch.utils.data import Dataset

from world_model_v1.batching import _pad_modality
from world_model_v1.data import (IHM_HOURS, _cxr_timeline_records, _ihm_window, _record_timestamps,
                  _select_records, sample_to_modalities)


MODALITIES = ("time_series", "image", "text", "ecg")
PROTOCOL = "ihm48-stay-static-v1"
DEFAULT_ROOT = "/home/a1866823/Project/Dataset/MIMIC-IV/longitudinal_mimic4_ihm_preprocessed"
DEFAULT_IMAGE_TIMELINE_DIR = "/home/a1866823/Project/Dataset/MIMIC-IV/longitudinal_timelines"
PATTERNS = {members: i for i, members in enumerate(
    members for count in range(len(MODALITIES), 0, -1)
    for members in combinations(range(len(MODALITIES)), count))}


def pattern_index(observed):
    return PATTERNS[tuple(np.flatnonzero(observed))]


def _candidates(sample, name, start, cutoff):
    end, begin, release = _record_timestamps(sample[name], name)
    keep = (start <= begin) & (start <= end) & (end <= cutoff) & (release <= cutoff)
    return np.flatnonzero(keep), end


def select_indices(sample, image_timeline_dir=DEFAULT_IMAGE_TIMELINE_DIR):
    """Select the target time series and one available record per other modality."""
    window = _ihm_window(sample, full_trajectory=True)
    if window is None or sample.get("label") is None:
        return None
    target = window[2]
    start = np.datetime64(sample["time_series"]["start_time"][target], "us")
    cutoff = start + np.timedelta64(IHM_HOURS, "h")
    images, image_end = _candidates(sample, "image", start, cutoff)
    image = text = None
    if len(images):
        cxr = _cxr_timeline_records(sample, Path(image_timeline_dir))
        frontal = (i for i in images if (cxr["image"][i].get("view_position") or "").strip().upper()
                   in ("AP", "PA"))
        image = max(frontal, key=image_end.__getitem__, default=None)
        if image is not None:
            study = cxr["image"][image]["study_id"]
            reports, text_end = _candidates(sample, "text", start, cutoff)
            paired = (i for i in reports if cxr["text"][i]["study_id"] == study
                      and sample["text"]["attention_mask"][i].any())
            text = max(paired, key=text_end.__getitem__, default=None)

    ecgs, ecg_end = _candidates(sample, "ecg", start, cutoff)
    waves = sample["ecg"]
    for i in sorted(ecgs, key=ecg_end.__getitem__, reverse=True):
        valid = waves["step_mask"][i, :, None] & waves["value_mask"][i] & np.isfinite(waves["data"][i])
        if valid.any():
            return dict(time_series=target, image=image, text=text, ecg=i)
    return dict(time_series=target, image=image, text=text, ecg=None)


def extract_sample(sample, image_size=128, *, image_timeline_dir=DEFAULT_IMAGE_TIMELINE_DIR):
    indices = select_indices(sample, image_timeline_dir)
    if indices is None:
        return None, None
    snapshot = dict(sample)
    for name, index in indices.items():
        snapshot[name] = _select_records(sample[name], [] if index is None else [index])
    snapshot["modality_mask"] = {name: int(index is None) for name, index in indices.items()}
    encoded = sample_to_modalities(snapshot, image_size, copy_arrays=False, full_trajectory=True)
    records = {name: encoded[name] for name in MODALITIES if encoded[name]["valid"].any()}
    if not records:
        return None, None
    if "text" in records:
        text = records["text"]
        text["sequence_lengths"] = text["valid"][0].nonzero(as_tuple=True)[0][-1:] + 1
    observed = [name in records for name in MODALITIES]
    label = encoded["label"]
    if label not in (0, 1):
        raise ValueError("IHM label must be binary")
    return dict(records=records, observed=observed, label=int(label), pattern=pattern_index(observed)), dict(
        cutoff=encoded["target_cutoff_at"], indices=indices)


class MIMICStatic(Dataset):
    def __init__(self, root, split, image_size=128, limit=None, rows=None,
                 image_timeline_dir=DEFAULT_IMAGE_TIMELINE_DIR):
        if rows is None:
            rows = [dict(path=str(path), split=split) for path in sorted((Path(root) / split).glob("*.pkl"))]
        self.rows = [row for row in rows if row["split"] == split][:limit]
        self.image_size = image_size
        self.image_timeline_dir = image_timeline_dir

    def __len__(self):
        return len(self.rows)

    def _load(self, index):
        row = self.rows[index]
        with Path(row["path"]).open("rb") as stream:
            sample = pickle.load(stream)
        for key in ("patient_id", "stay_id", "split"):
            if key in row and str(row[key]) != str(sample[key]):
                raise ValueError(f"Manifest/sample {key} mismatch")
        return sample

    def __getitem__(self, index):
        record, selection = extract_sample(self._load(index), self.image_size,
                                           image_timeline_dir=self.image_timeline_dir)
        if record is not None:
            record.update(index=index, selection=selection)
        return record

    def modality_count(self, index):
        indices = select_indices(self._load(index), self.image_timeline_dir)
        return 0 if indices is None else sum(i is not None for i in indices.values())


def collate_static(samples):
    """Pad the local sequence axis of the observed records on CPU."""
    valid = [sample for sample in samples if sample is not None]
    observed = torch.tensor([sample["observed"] for sample in valid], dtype=torch.bool).reshape(-1, len(MODALITIES))
    blocks = {}
    for column, name in enumerate(MODALITIES):
        rows = observed[:, column].nonzero(as_tuple=True)[0]
        if len(rows):
            block = _pad_modality(name, [valid[i]["records"][name] for i in rows.tolist()], include_positions=False)
            blocks[name] = dict(block, rows=rows)
    return dict(blocks=blocks, observed=observed,
                labels=torch.tensor([sample["label"] for sample in valid], dtype=torch.long),
                patterns=torch.tensor([sample["pattern"] for sample in valid], dtype=torch.long),
                indices=torch.tensor([sample["index"] for sample in valid], dtype=torch.long),
                skipped=len(samples) - len(valid))
