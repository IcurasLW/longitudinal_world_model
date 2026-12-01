import argparse
import json
from pathlib import Path

import torch

if not __package__:
    import sys
    directory = Path(__file__).resolve().parent
    sys.path.insert(0, str(directory.parent))
    __package__ = directory.name

from .config import ModelConfig, LossConfig
from .data import MIMICPatientTrajectories, make_data_loader
from .jepa import WorldModelJEPA
from .tasks import IHM, TASKS
from .train import run_joint_epoch


def write_metrics(metrics, path):
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    print(json.dumps(metrics, allow_nan=False))


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate an EMA longitudinal world model checkpoint")
    p.add_argument("--checkpoint", required=True,
                   help="Path to a trained WorldModelJEPA checkpoint file (best.pt or last.pt)")
    p.add_argument("--manifest", required=True,
                   help="Path to the manifest.json generated during the training run")
    p.add_argument("--split", choices=("val", "test"), default="test",
                   help="Dataset split to evaluate ('val' or 'test')")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                   help="Compute device such as 'cuda', 'cuda:0', or 'cpu'")
    p.add_argument("--output", required=True, help="Destination JSON file path for evaluation metrics")
    p.add_argument("--cpu-threads", type=int, default=4, help="PyTorch intra-op CPU thread count (integer >= 1)")
    p.add_argument("--workers", type=int, default=4, help="DataLoader worker processes (integer >= 0)")
    p.add_argument("--prefetch-factor", type=int, default=2,
                   help="Batches prefetched per DataLoader worker when --workers > 0 (integer >= 1)")
    p.add_argument("--batch-size", type=int, default=4, help="Patients per evaluation batch (integer >= 1)")
    p.add_argument("--index-cache", help="Optional override path for the task stay eligibility JSON cache")
    return p.parse_args()


def main():
    args = parse_args()
    torch.set_num_threads(args.cpu_threads)
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    task = TASKS[ckpt.get("task", IHM.name)]
    cfg = ModelConfig.from_checkpoint(ckpt["model_config"])
    loss_cfg = LossConfig(**ckpt["loss_config"])
    model = WorldModelJEPA(cfg, loss_cfg, num_labels=task.num_labels)
    model.load_state_dict(ckpt["model"])
    model.to(args.device)
    rows = json.loads(Path(args.manifest).read_text())
    index_cache = task.index_cache if args.index_cache is None else args.index_cache
    dataset = MIMICPatientTrajectories(rows, args.split, ckpt["image_size"], progress=True,
                                       index_cache=index_cache or None, index_workers=args.workers,
                                       image_timeline_dir=ckpt.get("image_timeline_dir"), task=task,
                                       history_steps=cfg.history_steps)
    loader = make_data_loader(dataset, batch_size=args.batch_size, workers=args.workers,
                              prefetch_factor=args.prefetch_factor, pin_memory=torch.device(args.device).type == "cuda",
                              modalities=cfg.modalities, history_steps=cfg.history_steps,
                              prediction_targets=loss_cfg.prediction_targets)
    metrics, _ = run_joint_epoch(model, loader, desc=args.split.capitalize())
    write_metrics(metrics, args.output)


if __name__ == "__main__":
    main()
