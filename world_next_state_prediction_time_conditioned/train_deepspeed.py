"""Train the joint longitudinal model on one node with DeepSpeed ZeRO 1."""
import argparse
from dataclasses import asdict
import hashlib
from itertools import chain, islice
import json
import os
from pathlib import Path
import random
from shutil import copytree, rmtree
from uuid import uuid4

import numpy as np
import torch
from torch import distributed as dist
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

if not __package__:
    import sys
    directory = Path(__file__).resolve().parent
    sys.path.insert(0, str(directory.parent))
    __package__ = directory.name

from .config import LossConfig, ModelConfig
from .data import MIMICPatientTrajectories, build_manifest, filter_ihm_manifest, make_data_loader
from .evaluation import binary_metrics
from .jepa import JOINT_CHECKPOINT_KIND, WorldModelJEPA
from .train import (BEST_EPOCH_METRIC, link_checkpoint, resume_best_checkpoint,
                    save_epoch_checkpoint, validation_mean_f1_auroc)


def parse_args():
    parser = argparse.ArgumentParser(description="Train the joint IHM model with DeepSpeed ZeRO 1")
    parser.add_argument("--data-root",
                        default="/home/a1866823/Project/Dataset/MIMIC-IV/longitudinal_mimic4_ihm_preprocessed")
    parser.add_argument("--image-timeline-dir",
                        default="/home/a1866823/Project/Dataset/MIMIC-IV/longitudinal_timelines")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--index-cache", default="runs/data_cache/ihm48_index.json")
    parser.add_argument("--manifest", help="Previously generated manifest JSON")

    parser.add_argument("--image-patch", type=int, default=16)
    parser.add_argument("--image-step", type=int, default=8)
    parser.add_argument("--ecg-patch", type=int, default=64)
    parser.add_argument("--ecg-step", type=int, default=32)
    parser.add_argument("--time-scale-hours", type=float, default=24.0)
    parser.add_argument("--encoder-layers", type=int, default=1, help="Transformer blocks per modality encoder")
    parser.add_argument("--backbone-layers", type=int, default=2, help="Number of Transformer blocks")
    parser.add_argument("--backbone-dim", dest="dim", type=int, default=128, help="Shared embedding dimension")
    parser.add_argument("--backbone-heads", dest="heads", type=int, default=4, help="Attention heads per block")
    parser.add_argument("--backbone-ffn-dim", type=int, help="FFN hidden dimension (default: 4 times dim)")
    parser.add_argument("--backbone-dropout", dest="dropout", type=float, default=0.1, help="Residual and FFN dropout")
    parser.add_argument("--backbone-attention-dropout", type=float, help="Attention dropout (default: dropout)")

    parser.add_argument("--objective", choices=("joint",), default="joint")
    parser.add_argument("--prediction-weight", type=float, default=1.0, help="Next-state loss weight")
    parser.add_argument("--task-weight", type=float, default=1.0, help="IHM classification loss weight")

    parser.add_argument("--output", default="runs/world_next_state_prediction_time_conditioned_deepspeed")
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    parser.add_argument("--local-rank", "--local_rank", type=int, default=-1, help=argparse.SUPPRESS)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=2, help="Patients per GPU")
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4,
                        help="Training batches per optimizer update")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--prefetch-factor", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=0.0003)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--cpu-threads", type=int, default=8)
    parser.add_argument("--pin-memory", type=int, choices=(0, 1), default=1, help="Pin CUDA input memory (1 or 0)")
    parser.add_argument("--limit", type=int, help="Smoke-test patient limit per split")
    parser.add_argument("--max-steps", type=int, help="Maximum training batches per epoch")
    parser.add_argument("--resume", help="Path to the ZeRO 1 run's last.pt or best.pt")
    parser.add_argument("--evaluate", action="store_true", help="Evaluate the selected checkpoint on val and test")
    args = parser.parse_args()
    if args.gradient_accumulation_steps < 1:
        parser.error("--gradient-accumulation-steps must be at least 1")
    return args


def cuda_device(local_rank, device_type):
    if local_rank < 0:
        raise SystemExit("Launch with torchrun --standalone --nproc-per-node=2 train_deepspeed.py")
    count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if local_rank == 0:
        devices = [dict(device=f"{device_type}:{i}", name=torch.cuda.get_device_name(i)) for i in range(count)]
        print(json.dumps(dict(event="visible_gpus", count=count, devices=devices,
                              cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"))), flush=True)
    if local_rank >= count:
        raise RuntimeError(f"Local rank {local_rank} cannot access its GPU ({count} CUDA GPUs available)")
    torch.cuda.set_device(local_rank)
    return torch.device(device_type, local_rank)


def run_joint_epoch(engine, loader, *, training=False, max_steps=None, desc=None):
    model = engine.module
    runner = engine if training else model
    runner.train(training)
    rank, world_size = dist.get_rank(), dist.get_world_size()
    device = engine.device
    weights = torch.tensor((model.loss_cfg.prediction, model.loss_cfg.task), device=device)
    trainable = tuple(p for p in model.parameters() if p.requires_grad)
    sums = torch.zeros(2, device=device, dtype=torch.float64)
    counts = torch.zeros(2, device=device, dtype=torch.long)
    labels, logits = [], []
    optimizer_steps = 0
    accumulation_steps = engine.gradient_accumulation_steps() if training else 1
    size = len(loader) if max_steps is None else min(len(loader), max_steps)
    batches = tqdm(islice(loader, size), total=size, desc=desc, disable=rank != 0, dynamic_ncols=True)

    with torch.set_grad_enabled(training):
        for index, batch in enumerate(batches):
            if training:
                if index % accumulation_steps == 0:
                    group_batches = min(accumulation_steps, size - index)
                    group_end = index + group_batches
                    has_gradients = False
                boundary = index + 1 == group_end
                engine.set_gradient_accumulation_boundary(boundary)
            result = runner(batch)
            finite = torch.isfinite(result["loss"])
            if training:
                stats = torch.cat((result["counts"], (~finite).long().view(1)))
                dist.all_reduce(stats)
                pairs, stays, nonfinite = stats.tolist()
                if nonfinite:
                    raise FloatingPointError("Nonfinite joint loss")
                if pairs or stays:
                    # ZeRO averages rank gradients. Normalize each task by its global count.
                    loss = world_size * ((result["sums"] / stats[:2].clamp_min(1)) * weights).sum()
                    # Scale by the actual group size, including the last partial group.
                    engine.backward(loss / group_batches, scale_wrt_gas=False)
                    has_gradients = True
                    del loss
                if boundary and has_gradients:
                    # Ranks can observe different modalities. Reduce the same parameters on every rank.
                    for param in trainable:
                        if param.grad is None:
                            param.grad = torch.zeros_like(param)
                    engine.allreduce_gradients()
                    engine.step()
                    optimizer_steps += 1
            else:
                if not finite:
                    raise FloatingPointError("Nonfinite joint loss")
                keep = result["label_mask"]
                labels.extend(result["labels"][keep].cpu().tolist())
                logits.extend(result["logits"][keep].cpu().tolist())
            sums += result["sums"].detach()
            counts += result["counts"]
            del result

    dist.all_reduce(sums)
    dist.all_reduce(counts)
    prediction, task = (sums / counts.clamp_min(1)).tolist()
    pairs, stays = counts.tolist()
    if pairs + stays == 0:
        raise ValueError("The epoch contains no valid next-state pairs or labeled stays")
    total = model.loss_cfg.prediction * prediction + model.loss_cfg.task * task
    metrics = dict(total=total, prediction=prediction, task=task, state_pairs=pairs, labeled_stays=stays)
    if not training:
        parts = [None] * world_size
        dist.all_gather_object(parts, (labels, logits))
        if rank == 0:
            label_chunks, logit_chunks = zip(*parts)
            metrics["classification"] = binary_metrics(list(chain.from_iterable(label_chunks)),
                                                       list(chain.from_iterable(logit_chunks)))
    return metrics, optimizer_steps


def _limit_patients(rows, limit):
    if limit is None:
        return rows
    selected = {"train": set(), "val": set(), "test": set()}
    kept = []
    for row in rows:
        group = selected[row["split"]]
        patient = str(row["patient_id"])
        if patient in group or len(group) < limit:
            group.add(patient)
            kept.append(row)
    return kept


def main():
    args = parse_args()
    cfg = ModelConfig(
        dim=args.dim, heads=args.heads, backbone_layers=args.backbone_layers, dropout=args.dropout,
        encoder_layers=args.encoder_layers,
        backbone_ffn_dim=args.backbone_ffn_dim, backbone_attention_dropout=args.backbone_attention_dropout,
        image_patch=args.image_patch, image_step=args.image_step,
        ecg_patch=args.ecg_patch, ecg_step=args.ecg_step, time_scale_hours=args.time_scale_hours,
    )
    loss_cfg = LossConfig(objective=args.objective, prediction=args.prediction_weight, task=args.task_weight)

    local_rank = int(os.environ.get("LOCAL_RANK", args.local_rank))
    device = cuda_device(local_rank, args.device)
    os.environ["LOCAL_RANK"] = str(local_rank)
    loader_options = dict(
        batch_size=args.batch_size, workers=args.workers, prefetch_factor=args.prefetch_factor,
        pin_memory=device.type == "cuda" and bool(args.pin_memory),
        modalities=cfg.modalities, multiprocessing_context="spawn",
    )

    import deepspeed

    deepspeed.init_distributed(dist_backend="nccl", auto_mpi_discovery=False)
    rank, world_size = dist.get_rank(), dist.get_world_size()

    torch.set_num_threads(args.cpu_threads)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    index_options = dict(index_cache=args.index_cache or None, workers=min(args.workers, 4), progress=True)
    shared_rows = [None]
    if rank == 0:
        if args.manifest:
            rows = filter_ihm_manifest(json.loads(Path(args.manifest).read_text()), **index_options)
        else:
            rows = build_manifest(args.data_root, **index_options)
        shared_rows[0] = _limit_patients(rows, args.limit)
    dist.broadcast_object_list(shared_rows)
    rows = shared_rows[0]
    manifest = json.dumps(rows, sort_keys=True, ensure_ascii=False)
    manifest_hash = hashlib.sha256(manifest.encode()).hexdigest()
    image_timeline_dir = args.image_timeline_dir or None

    def load_split(split):
        dataset = MIMICPatientTrajectories(rows, split, args.image_size, prevalidated=True,
                                          image_timeline_dir=image_timeline_dir)
        sampler = (DistributedSampler(dataset, seed=args.seed) if split == "train"
                   else range(rank, len(dataset), world_size))
        return make_data_loader(dataset, sampler=sampler, **loader_options)

    train_loader = load_split("train")
    train_sampler = train_loader.sampler
    print(json.dumps(dict(event="train_dataloader", rank=rank, world_size=world_size,
                          device=str(device), patients=len(train_sampler), batches=len(train_loader))),
          flush=True)
    val_loader = load_split("val")

    model = WorldModelJEPA(cfg, loss_cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    engine, _, _, _ = deepspeed.initialize(model=model, optimizer=optimizer, config={
        "train_micro_batch_size_per_gpu": args.batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "gradient_clipping": args.grad_clip,
        "zero_optimization": {"stage": 1, "overlap_comm": False, "contiguous_gradients": False},
    })
    engine.enable_backward_allreduce = False

    metadata = dict(kind=JOINT_CHECKPOINT_KIND, model_config=asdict(cfg), loss_config=asdict(loss_cfg),
                    image_size=args.image_size, manifest_sha256=manifest_hash)
    output = Path(args.output)
    best_path = output / "best.pt"
    last_path = output / "last.pt"
    checkpoint_dir = output / "deepspeed"
    if rank == 0:
        output.mkdir(parents=True, exist_ok=True)
        (output / "manifest.json").write_text(manifest + "\n")
        saved_tags = {path: torch.load(path, map_location="cpu", weights_only=True).get("deepspeed_tag")
                      for path in (best_path, last_path) if path.is_file()}
        previous_tags = set(saved_tags.values())
    start_epoch, global_step, best = 1, 0, None
    if args.resume:
        resume_path = Path(args.resume)
        checkpoint = torch.load(resume_path, map_location="cpu")
        for key, value in metadata.items():
            previous = checkpoint.get(key)
            if key == "model_config" and previous is not None:
                previous = asdict(ModelConfig.from_checkpoint(previous))
            if previous != value:
                raise ValueError(f"Resume checkpoint {key} mismatch")
        tag = checkpoint.get("deepspeed_tag")
        if tag is None or checkpoint.get("deepspeed_world_size") != world_size:
            raise ValueError("Resume requires a ZeRO 1 checkpoint saved with the same number of GPUs")
        directory = resume_path.parent / "deepspeed"
        loaded, _ = engine.load_checkpoint(str(directory), tag=tag)
        if loaded is None:
            raise FileNotFoundError(directory / tag)
        start_epoch, global_step = checkpoint["epoch"] + 1, checkpoint["global_step"]
        source_best, best, best_checkpoint = resume_best_checkpoint(resume_path, checkpoint)
        if rank == 0 and best is not None and source_best.resolve() != best_path.resolve():
            best_tag = best_checkpoint["deepspeed_tag"]
            source_shards = source_best.parent / "deepspeed" / best_tag
            target_shards = checkpoint_dir / best_tag
            if not target_shards.is_dir():
                staging = checkpoint_dir / f".{uuid4().hex}.tmp"
                copytree(source_shards, staging)
                staging.replace(target_shards)
            link_checkpoint(source_best, best_path)
            saved_tags[best_path] = best_tag
        del checkpoint, best_checkpoint
    for epoch in range(start_epoch, args.epochs + 1):
        train_sampler.set_epoch(epoch)
        torch.manual_seed(args.seed + (epoch - 1) * world_size + rank)
        train_metrics, steps = run_joint_epoch(engine, train_loader, training=True, max_steps=args.max_steps,
                                               desc=f"Train {epoch}/{args.epochs}")
        global_step += steps
        validation, _ = run_joint_epoch(engine, val_loader, desc=f"Val {epoch}/{args.epochs}")
        selection = [validation_mean_f1_auroc(validation), f"epoch-{epoch}-{uuid4().hex}"] if rank == 0 else [None, None]
        dist.broadcast_object_list(selection)
        score, tag = selection
        improved = score is not None and (best is None or score > best)
        if improved:
            best = score
        if not engine.save_checkpoint(str(checkpoint_dir), tag=tag, save_latest=False):
            raise OSError(f"Could not save DeepSpeed checkpoint {tag}")
        if rank != 0:
            continue
        record = dict(epoch=epoch, optimizer_steps=steps, global_step=global_step,
                      selection_metric=BEST_EPOCH_METRIC, validation_score=score,
                      train=train_metrics, validation=validation)
        with (output / "metrics.jsonl").open("a") as handle:
            handle.write(json.dumps(record, allow_nan=False) + "\n")
        checkpoint = dict(**metadata, image_timeline_dir=image_timeline_dir, model=model.state_dict(), epoch=epoch,
                          global_step=global_step, best_val_score=best, metrics=record,
                          deepspeed_tag=tag, deepspeed_world_size=world_size)
        save_epoch_checkpoint(checkpoint, last_path, best_path if improved else None)
        previous_tags.update(saved_tags.values())
        saved_tags[last_path] = tag
        if improved:
            saved_tags[best_path] = tag
        # Remove shards only after both checkpoint files point to saved states.
        for old_tag in previous_tags.difference(saved_tags.values()):
            if old_tag and Path(old_tag).name == old_tag and old_tag.startswith(("epoch-", "best-epoch-")):
                old_checkpoint = checkpoint_dir / old_tag
                if old_checkpoint.is_dir():
                    rmtree(old_checkpoint)
        previous_tags.clear()
        print(json.dumps(record, allow_nan=False), flush=True)

    if args.evaluate:
        del train_loader
        dist.barrier()
        evaluation_path = best_path if best is not None else last_path
        if best is None and args.resume and not last_path.is_file():
            evaluation_path = Path(args.resume)
        checkpoint = torch.load(evaluation_path, map_location="cpu")
        model.load_state_dict(checkpoint["model"])
        del checkpoint
        test_loader = load_split("test")
        for split, loader in (("val", val_loader), ("test", test_loader)):
            metrics, _ = run_joint_epoch(engine, loader, desc=split.capitalize())
            if rank == 0:
                (output / f"{split}_metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
                print(json.dumps({"split": split, **metrics}, allow_nan=False), flush=True)

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
