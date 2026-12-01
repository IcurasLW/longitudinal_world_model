import argparse
import hashlib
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
from .jepa import JOINT_CHECKPOINT_KIND, WorldModelJEPA
from .tasks import IHM, TASKS
from .train import run_joint_epoch


def write_metrics(metrics, path):
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    print(json.dumps(metrics, allow_nan=False))


def main():
    p = argparse.ArgumentParser(description="Evaluate a longitudinal world model checkpoint")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--split", choices=("val", "test"), default="test")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--output", required=True)
    p.add_argument("--interactions", action="store_true")
    p.add_argument("--cpu-threads", type=int, default=4)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--prefetch-factor", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--index-cache", help="Override the checkpoint task's index cache")
    args = p.parse_args()
    torch.set_num_threads(args.cpu_threads)
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    if ckpt.get("kind") != JOINT_CHECKPOINT_KIND:
        p.error(f"Expected a {JOINT_CHECKPOINT_KIND} checkpoint")
    if args.interactions:
        p.error("--interactions is only supported for previous world models")
    task = TASKS[ckpt.get("task", IHM.name)]
    model = WorldModelJEPA(ModelConfig.from_checkpoint(ckpt["model_config"]), LossConfig(**ckpt["loss_config"]),
                           num_labels=task.num_labels)
    model.load_state_dict(ckpt["model"])
    model.to(args.device)
    rows = json.loads(Path(args.manifest).read_text())
    digest = hashlib.sha256(json.dumps(rows, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    if digest != ckpt["manifest_sha256"]:
        raise ValueError("Use the joint training run's manifest")
    index_cache = task.index_cache if args.index_cache is None else args.index_cache
    dataset = MIMICPatientTrajectories(rows, args.split, ckpt["image_size"], progress=True,
                                       index_cache=index_cache or None, index_workers=min(args.workers, 4),
                                       image_timeline_dir=ckpt.get("image_timeline_dir"), task=task)
    loader = make_data_loader(dataset, batch_size=args.batch_size, workers=args.workers,
                              prefetch_factor=args.prefetch_factor, pin_memory=torch.device(args.device).type == "cuda",
                              modalities=model.cfg.modalities)
    metrics, _ = run_joint_epoch(model, loader, desc=args.split.capitalize())
    write_metrics(metrics, args.output)


if __name__ == "__main__":
    main()
