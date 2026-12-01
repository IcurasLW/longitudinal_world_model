"""Train and evaluate FuseMoE or Flex-MoE on 48-hour IHM snapshots."""
import argparse
from contextlib import closing
import hashlib
from itertools import islice
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from world_model_v1.data import _ordered_map, build_manifest, filter_ihm_manifest
from world_model_v1.evaluation import binary_metrics
from world_model_v1.train import save_epoch_checkpoint
from .data import (DEFAULT_IMAGE_TIMELINE_DIR, DEFAULT_ROOT, MODALITIES, PROTOCOL,
                   MIMICStatic, collate_static)
from .models import StaticBaseline


def run_epoch(model, loader, device, training, optimizer=None, max_batches=None, desc=None):
    model.train(optimizer is not None)
    labels, margins, observed, indices = [], [], [], []
    sums = torch.zeros(2, dtype=torch.float64, device=device)
    total = batches = skipped = updates = 0
    group_size = training.get("gradient_accumulation_steps", 1)
    steps = len(loader) if max_batches is None else min(len(loader), max_batches)
    auxiliary_weight = training["gate_loss_weight"] if model.name == "flexmoe" else 1.0
    progress = tqdm(islice(loader, steps), total=steps, desc=desc, dynamic_ncols=True, disable=desc is None)
    with torch.set_grad_enabled(optimizer is not None):
        for index, batch in enumerate(progress):
            if optimizer is not None and index % group_size == 0:
                optimizer.zero_grad(set_to_none=True)
                group_batches = min(group_size, steps - index)
                group_end = index + group_batches
                has_gradients = False
            skipped += batch["skipped"]
            n = len(batch["labels"])
            if n:
                target = batch["labels"].to(device, non_blocking=True)
                logits, auxiliary = model(batch)
                task = F.cross_entropy(logits, target)
                auxiliary = torch.as_tensor(auxiliary, device=device).reshape(())
                loss = task + auxiliary_weight * auxiliary
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite loss")
                if optimizer is not None:
                    (loss / group_batches).backward()
                    has_gradients = True
                total += n
                batches += 1
                sums += n * torch.stack((task.detach(), auxiliary.detach()))
                labels.append(batch["labels"])
                margins.append((logits[:, 1] - logits[:, 0]).detach())
                observed.append(batch["observed"])
                indices.append(batch["indices"])
            if optimizer is not None and index + 1 == group_end and has_gradients:
                torch.nn.utils.clip_grad_norm_(model.parameters(), training["grad_clip"], error_if_nonfinite=True)
                optimizer.step()
                updates += 1
    if not total:
        raise ValueError("No eligible labeled 48-hour IHM snapshots")
    labels = torch.cat(labels)
    margins = torch.cat(margins).float().cpu()
    result = binary_metrics(labels.tolist(), margins.tolist())
    task_loss, auxiliary_loss = (sums / total).tolist()
    result.update(task_loss=task_loss, auxiliary_loss=auxiliary_loss, batches=batches,
                  skipped_samples=skipped, optimizer_steps=updates)
    predictions = dict(labels=labels.numpy(), logits=margins.numpy(), probabilities=margins.sigmoid().numpy(),
                       observed=torch.cat(observed).numpy(), indices=torch.cat(indices).numpy())
    return result, predictions


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("fusemoe", "flexmoe"))
    parser.add_argument("--config", default="configs/baselines_mimiciv.json")
    parser.add_argument("--data-root", "--root", default=DEFAULT_ROOT)
    parser.add_argument("--image-timeline-dir", default=DEFAULT_IMAGE_TIMELINE_DIR)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--manifest", help="Use the same stay manifest as the world model")
    parser.add_argument("--index-cache", default="runs/data_cache/ihm48_index.json")
    parser.add_argument("--output")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--gradient-accumulation-steps", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--smoke", action="store_true", help="Limit each split and run up to two training batches")
    parser.add_argument("--resume", action="store_true", help="Resume from last.pt in the output directory")
    parser.add_argument("--evaluate", action="store_true", help="Evaluate best.pt in the output directory")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    config = json.loads(Path(args.config).read_text())
    training = config["training"]
    training.setdefault("gradient_accumulation_steps", 1)
    if args.smoke:
        training.update(epochs=1, batch_size=4, workers=0)
    for name in ("epochs", "batch_size", "gradient_accumulation_steps", "workers"):
        value = getattr(args, name)
        if value is not None:
            training[name] = value
    if min(training["epochs"], training["batch_size"], training["gradient_accumulation_steps"]) < 1:
        raise ValueError("Epochs, batch size and gradient accumulation must be positive")
    if args.smoke and training["epochs"] > 2:
        raise ValueError("Smoke runs are limited to two epochs")
    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Run on a node with an allocated GPU.")
        torch.cuda.set_device(device.index if device.index is not None else 0)
    elif args.model == "flexmoe":
        raise RuntimeError("Flex-MoE FastMoE requires CUDA.")
    torch.set_num_threads(training["cpu_threads"])
    seed = training["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    index_options = dict(limit=24 if args.smoke else None, index_cache=args.index_cache or None,
                         workers=min(training["workers"], 4), full_trajectory=True, progress=True)
    if args.manifest:
        rows = filter_ihm_manifest(json.loads(Path(args.manifest).read_text()), **index_options)
    else:
        rows = build_manifest(args.data_root, **index_options)
    datasets = {split: MIMICStatic(args.data_root, split, args.image_size, rows=rows,
                                  image_timeline_dir=args.image_timeline_dir)
                for split in ("train", "val", "test")}
    manifest = json.dumps(rows, sort_keys=True, ensure_ascii=False)
    metadata = dict(protocol=PROTOCOL, image_size=args.image_size, image_timeline_dir=args.image_timeline_dir,
                    manifest_sha256=hashlib.sha256(manifest.encode()).hexdigest(),
                    splits={split: len(dataset) for split, dataset in datasets.items()})
    default_output = f"runs/baselines/{'static_ihm48_smoke' if args.smoke else 'static_ihm48'}/{args.model}"
    output = Path(args.output or default_output)
    output.mkdir(parents=True, exist_ok=True)
    last_path, best_path = output / "last.pt", output / "best.pt"
    config_path = output / "config.json"
    project = Path(__file__).resolve().parents[1]
    source_paths = ("baselines/train.py", "baselines/data.py", "baselines/models.py", "baselines/encoders.py",
                    "data.py", "encoders.py", "baselines/Flex-MoE/models.py", "baselines/Flex-MoE/moe_module.py",
                    "baselines/FuseMoE/src/core/module.py", "baselines/FuseMoE/src/core/sparse_moe.py")
    source = {path: hashlib.sha256((project / path).read_bytes()).hexdigest() for path in source_paths}
    run_config = dict(model=args.model, config=config, data=metadata, smoke_only=args.smoke,
                      source_sha256=source, torch_version=torch.__version__, numpy_version=np.__version__)
    if args.resume or args.evaluate:
        previous = json.loads(config_path.read_text())
        for key in ("model", "data", "smoke_only", "source_sha256"):
            if previous[key] != run_config[key]:
                raise ValueError(f"Checkpoint {key} differs from current run")
        if any(previous["config"].get(key) != config.get(key) for key in ("encoder", args.model, "record_lengths")):
            raise ValueError("Checkpoint architecture differs")
    elif any(path.exists() for path in (last_path, best_path, output / "metrics.jsonl")):
        raise ValueError("Output already exists. Use --resume or a different --output directory.")
    config_path.write_text(json.dumps(run_config, indent=2) + "\n")
    (output / "manifest.json").write_text(manifest + "\n")

    model = StaticBaseline(args.model, config, str(device), image_size=args.image_size).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=training["lr"], weight_decay=training["weight_decay"])
    start_epoch, global_step, best = 1, 0, float("inf")
    if args.resume:
        checkpoint = torch.load(last_path, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_epoch, global_step = checkpoint["epoch"] + 1, checkpoint["global_step"]
        best = checkpoint["best_val_score"]
        torch.set_rng_state(checkpoint["torch_rng"])
        np.random.set_state(checkpoint["numpy_rng"])
        random.setstate(checkpoint["python_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
        del checkpoint
        if best_path.stat().st_mtime_ns > last_path.stat().st_mtime_ns:
            best = min(best, torch.load(best_path, map_location="cpu", weights_only=False)["best_val_score"])

    workers = training["workers"]
    loader_args = dict(batch_size=training["batch_size"], num_workers=workers, collate_fn=collate_static,
                       pin_memory=device.type == "cuda" and bool(training.get("pin_memory", 1)),
                       generator=torch.Generator().manual_seed(seed))
    if workers:
        loader_args.update(persistent_workers=True, prefetch_factor=training.get("prefetch_factor", 2))
    val_loader = DataLoader(datasets["val"], **loader_args)
    print(json.dumps(dict(model=args.model, smoke_only=args.smoke, device=str(device),
                          splits=metadata["splits"], parameters=sum(p.numel() for p in model.parameters()))),
          flush=True)
    if not args.evaluate:
        order = list(range(len(datasets["train"])))
        train_loader = DataLoader(datasets["train"], sampler=order, **loader_args)
        warm_up = training["warm_up_epochs"] if args.model == "flexmoe" else 0
        if start_epoch <= warm_up:
            with closing(_ordered_map(datasets["train"].modality_count, order, min(workers, 4))) as counts:
                modality_counts = list(tqdm(counts, total=len(order), desc="Count observed modalities"))
        for epoch in range(start_epoch, training["epochs"] + 1):
            began = time.monotonic()
            generator = torch.Generator().manual_seed(seed + epoch)
            order[:] = torch.randperm(len(order), generator=generator).tolist()
            if epoch <= warm_up:
                order.sort(key=lambda index: -modality_counts[index])
            train_metrics, _ = run_epoch(model, train_loader, device, training, optimizer,
                                         max_batches=2 if args.smoke else None, desc=f"Train {epoch}")
            val_metrics, _ = run_epoch(model, val_loader, device, training, desc=f"Val {epoch}")
            global_step += train_metrics["optimizer_steps"]
            score = val_metrics["bce"]
            improved = score < best
            best = min(best, score)
            checkpoint = dict(model=model.state_dict(), optimizer=optimizer.state_dict(), epoch=epoch,
                              global_step=global_step, best_val_score=best, config=run_config,
                              torch_rng=torch.get_rng_state(), numpy_rng=np.random.get_state(),
                              python_rng=random.getstate(),
                              cuda_rng=torch.cuda.get_rng_state_all() if device.type == "cuda" else [])
            save_epoch_checkpoint(checkpoint, last_path, best_path if improved else None)
            record = dict(epoch=epoch, global_step=global_step, seconds=round(time.monotonic() - began, 2),
                          selection_metric="validation.bce", train=train_metrics, val=val_metrics)
            with (output / "metrics.jsonl").open("a") as stream:
                stream.write(json.dumps(record, allow_nan=False) + "\n")
            print(json.dumps(record, allow_nan=False), flush=True)
        del train_loader
    del optimizer

    checkpoint = torch.load(best_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model"])
    best_epoch = checkpoint["epoch"]
    del checkpoint
    test_loader = DataLoader(datasets["test"], **loader_args)
    test_metrics, predictions = run_epoch(model, test_loader, device, training, desc="Test")
    observed = predictions["observed"]
    groups = {f"missing_{name}": ~observed[:, i] for i, name in enumerate(MODALITIES)}
    groups.update(all_observed=observed.all(axis=1), any_missing=~observed.all(axis=1))
    grouped = {name: binary_metrics(predictions["labels"][mask].tolist(), predictions["logits"][mask].tolist())
               for name, mask in groups.items() if mask.any()}
    result = dict(model=args.model, smoke_only=args.smoke, best_epoch=best_epoch, test=test_metrics, groups=grouped)
    (output / "test_metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    np.savez_compressed(output / "test_predictions.npz", **predictions)
    print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
