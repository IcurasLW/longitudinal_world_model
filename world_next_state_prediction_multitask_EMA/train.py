"""Train the longitudinal backbone with an EMA target world and stay classification head."""
import argparse
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import random
from shutil import copyfile
from time import perf_counter

import numpy as np
import torch
from tqdm import tqdm

if not __package__:
    import sys
    directory = Path(__file__).resolve().parent
    sys.path.insert(0, str(directory.parent))
    __package__ = directory.name

from .config import LossConfig, ModelConfig
from .data import MIMICPatientTrajectories, build_manifest, filter_manifest, make_data_loader
from .evaluation import classification_metrics
from .jepa import JOINT_CHECKPOINT_KIND, WorldModelJEPA
from .tasks import IHM, TASKS, add_task_arguments, set_task_defaults

BEST_EPOCH_METRIC = "validation.mean_macro_f1_auroc"


def parse_args():
    parser = argparse.ArgumentParser(description="Train EMA next-state prediction and MIMIC-IV classification jointly")
    add_task_arguments(parser)
    parser.add_argument("--image-size", type=int, default=256,
                        help="Square resize resolution in pixels for CXR images (positive integer)")
    parser.add_argument("--patient-cache",
                        help="Directory for cached per-patient .pt files (matching task, image-size, and history-steps); pass '' to disable")
    parser.add_argument("--prepare-patient-cache", action="store_true",
                        help="Pre-build --patient-cache entries (requires a non-empty --patient-cache path) and exit")
    parser.add_argument("--bucket-batches", type=int, choices=(0, 1), default=1,
                        help="Group training patients of similar byte size into balanced batches (1=enable, 0=disable)")
    parser.add_argument("--manifest", help="Path to an existing manifest.json to reuse instead of scanning --data-root")

    parser.add_argument("--history-steps", type=int, default=24,
                        help="Max historical event steps retained up to each stay cutoff (integer >= 2)")
    parser.add_argument("--prediction-targets", type=int, default=1,
                        help="Max target steps sampled without replacement per trajectory (integer >= 1; step 0 is excluded)")
    parser.add_argument("--ema-schedule", choices=("fixed", "cosine"), default="fixed",
                        help="EMA momentum schedule for target_world: 'fixed' keeps --ema-decay; 'cosine' ramps to --ema-end")
    parser.add_argument("--ema-decay", type=float, default=0.996,
                        help="Target model EMA momentum in [0, 1) (fixed value, or initial value when --ema-schedule=cosine)")
    parser.add_argument("--ema-end", type=float, default=1.0,
                        help="Final target model EMA momentum in [ema-decay, 1.0] when --ema-schedule=cosine")

    parser.add_argument("--image-patch", type=int, default=16,
                        help="ViT square patch size in pixels (positive integer)")
    parser.add_argument("--image-step", type=int, default=8,
                        help="ViT sliding-window stride in pixels (integer in [1, image-patch])")
    parser.add_argument("--ecg-patch", type=int, default=64,
                        help="ECG waveform patch length in samples (positive integer)")
    parser.add_argument("--ecg-step", type=int, default=32,
                        help="ECG sliding-window stride in samples (integer in [1, ecg-patch])")
    parser.add_argument("--time-scale-hours", type=float, default=24.0,
                        help="Positive scale in hours used to normalize timestamps in Time2Vec")
    parser.add_argument("--encoder-layers", type=int, default=1,
                        help="Number of Transformer blocks per modality encoder (integer >= 1)")
    parser.add_argument("--backbone-layers", type=int, default=2,
                        help="Number of causal Transformer blocks in PatientStateTransformer (integer >= 1)")
    parser.add_argument("--backbone-dim", dest="dim", type=int, default=128,
                        help="Shared embedding dimension divisible by --backbone-heads (integer >= 2)")
    parser.add_argument("--backbone-heads", dest="heads", type=int, default=4,
                        help="Attention heads per Transformer block (positive divisor of --backbone-dim)")
    parser.add_argument("--backbone-ffn-dim", type=int,
                        help="FFN hidden dimension in Transformer blocks (positive integer; defaults to 4 * backbone-dim)")
    parser.add_argument("--backbone-dropout", dest="dropout", type=float, default=0.1,
                        help="Residual and FFN dropout probability in [0, 1)")
    parser.add_argument("--backbone-attention-dropout", type=float,
                        help="Attention dropout probability in [0, 1) (defaults to --backbone-dropout)")

    parser.add_argument("--objective", choices=("joint",), default="joint",
                        help="Training objective ('joint' optimizes next-state and stay classification losses)")
    parser.add_argument("--prediction-weight", type=float, default=1.0,
                        help="Nonnegative weight for the EMA next-state cosine loss")
    parser.add_argument("--task-weight", type=float, default=1.0,
                        help="Nonnegative weight for the stay classification BCE loss")

    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                        help="Compute device such as 'cuda', 'cuda:0', or 'cpu'")
    parser.add_argument("--epochs", type=int, default=30, help="Total training epochs (integer >= 1)")
    parser.add_argument("--batch-size", type=int, default=2, help="Number of patients per micro-batch (integer >= 1)")
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4,
                        help="Micro-batches accumulated per optimizer and EMA update (integer >= 1)")
    parser.add_argument("--workers", type=int, default=4, help="DataLoader worker processes (integer >= 0)")
    parser.add_argument("--prefetch-factor", type=int, default=2,
                        help="Batches prefetched per DataLoader worker when --workers > 0 (integer >= 1)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for Python, NumPy, and PyTorch")
    parser.add_argument("--lr", type=float, default=0.0003, help="AdamW learning rate (positive float)")
    parser.add_argument("--weight-decay", type=float, default=0.01, help="AdamW weight decay (nonnegative float)")
    parser.add_argument("--grad-clip", type=float, default=1.0, help="Max gradient L2 norm for clipping (positive float)")
    parser.add_argument("--cpu-threads", type=int, default=8, help="PyTorch intra-op CPU thread count (integer >= 1)")
    parser.add_argument("--pin-memory", type=int, choices=(0, 1), default=1,
                        help="Pin host memory in DataLoader when using CUDA (1=enable, 0=disable)")
    parser.add_argument("--limit", type=int, help="Optional max eligible patients per split for smoke testing (integer >= 1)")
    parser.add_argument("--max-steps", type=int, help="Optional max micro-batches per epoch (integer >= 1)")
    parser.add_argument("--resume", help="Path to a matching checkpoint (last.pt or best.pt) to resume training")
    parser.add_argument("--evaluate", action="store_true",
                        help="Evaluate the best (or last) checkpoint on val and test splits after training")
    args = parser.parse_args()
    set_task_defaults(args)
    if args.patient_cache is None:
        args.patient_cache = TASKS[args.task].patient_cache
    return args


def run_epoch(model, loader, *, optimizer=None, grad_clip=1.0, gradient_accumulation_steps=1,
                    max_steps=None, global_step=0, total_steps=1, progress=True, desc=None):
    training = optimizer is not None
    model.train(training)
    trainable = model.trainable_parameters() if training else ()
    device = next(model.parameters()).device
    sums = torch.zeros(2, device=device, dtype=torch.float64)
    counts = torch.zeros(2, device=device, dtype=torch.long)
    labels, logits = [], []
    optimizer_steps = 0
    last_ema_decay = None
    size = len(loader) if max_steps is None else min(len(loader), max_steps)
    started = perf_counter()
    iterator = iter(loader)
    loader_startup_ms = (perf_counter() - started) * 1000
    batches = tqdm(range(size), desc=desc, disable=not progress, dynamic_ncols=True)
    data_wait_ms, batch_mib = [], []
    with torch.set_grad_enabled(training):
        for index in batches:
            started = perf_counter()
            batch = next(iterator)
            data_wait_ms.append((perf_counter() - started) * 1000)
            payload = [block["data"] for block in batch.values() if isinstance(block, dict) and "data" in block]
            batch_mib.append(sum(tensor.numel() * tensor.element_size() for tensor in payload) / 2**20)
            if training and index % gradient_accumulation_steps == 0:
                optimizer.zero_grad(set_to_none=True)
                group_batches = min(gradient_accumulation_steps, size - index)
                group_end = index + group_batches
                has_gradients = False
            result = model(batch)

            loss, batch_counts = result["loss"], result["counts"]
            if training:
                if batch_counts.any():
                    (loss / group_batches).backward()
                    has_gradients = True
                if index + 1 == group_end and has_gradients:
                    torch.nn.utils.clip_grad_norm_(trainable, grad_clip, error_if_nonfinite=False)
                    optimizer.step()
                    optimizer_steps += 1
                    current_step = global_step + optimizer_steps
                    last_ema_decay = model.update_target(model.ema_momentum(current_step, total_steps))
            else:
                keep = result["label_mask"]
                labels.extend(result["labels"][keep].cpu().tolist())
                logits.extend(result["logits"][keep].cpu().tolist())
            sums += result["sums"].detach()
            counts += result["counts"]
            del result, loss

    prediction, task = (sums / counts.clamp_min(1)).tolist()
    pairs, stays = counts.tolist()
    total = model.loss_cfg.prediction * prediction + model.loss_cfg.task * task
    metrics = dict(total=total, prediction=prediction, task=task, state_pairs=pairs, labeled_stays=stays)
    if training and last_ema_decay is not None:
        metrics["ema_decay"] = round(float(last_ema_decay), 6)
    wait_p50, wait_p95 = np.percentile(data_wait_ms[1:] or data_wait_ms, [50, 95])
    metrics["data_wait_ms"] = dict(first=round(data_wait_ms[0], 2), startup=round(loader_startup_ms, 2),
                                   p50=round(float(wait_p50), 2), p95=round(float(wait_p95), 2))
    metrics["padded_input_mib_p95"] = round(float(np.percentile(batch_mib, 95)), 2)
    if not training:
        metrics["classification"] = classification_metrics(labels, logits)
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


def validation_mean_f1_auroc(validation):
    classification = validation.get("classification", {})
    f1, auroc = classification.get("macro_f1"), classification.get("auroc")
    return (f1 + auroc) / 2 if f1 is not None and auroc is not None else None


def resume_best_checkpoint(resume_path, checkpoint):
    score = validation_mean_f1_auroc(checkpoint.get("metrics", {}).get("validation", {}))
    best_path = resume_path.with_name("best.pt")
    if best_path != resume_path and best_path.is_file():
        previous_best = torch.load(best_path, map_location="cpu", weights_only=True)
        previous_score = validation_mean_f1_auroc(previous_best.get("metrics", {}).get("validation", {}))
        if (previous_best.get("kind") == checkpoint.get("kind") and previous_score is not None
                and previous_best.get("task", IHM.name) == checkpoint.get("task", IHM.name)
                and (score is None or previous_score >= score)):
            return best_path, previous_score, previous_best
    return resume_path, score, checkpoint


def link_checkpoint(source, target):
    temporary = target.with_suffix(".pt.tmp")
    temporary.unlink(missing_ok=True)
    try:
        os.link(source.resolve(), temporary)
    except OSError:
        copyfile(source, temporary)
    temporary.replace(target)
    temporary.unlink(missing_ok=True)


def save_epoch_checkpoint(checkpoint, last_path, best_path=None):
    temporary = last_path.with_suffix(".pt.tmp")
    temporary.unlink(missing_ok=True)
    torch.save(checkpoint, temporary)
    if best_path is not None:
        link_checkpoint(temporary, best_path)
    temporary.replace(last_path)


def main():
    args = parse_args()
    task = TASKS[args.task]
    cfg = ModelConfig(
        dim=args.dim, heads=args.heads, backbone_layers=args.backbone_layers, dropout=args.dropout,
        encoder_layers=args.encoder_layers,
        backbone_ffn_dim=args.backbone_ffn_dim, backbone_attention_dropout=args.backbone_attention_dropout,
        image_patch=args.image_patch, image_step=args.image_step,
        ecg_patch=args.ecg_patch, ecg_step=args.ecg_step,
        history_steps=args.history_steps, time_scale_hours=args.time_scale_hours,
        ema_schedule=args.ema_schedule, ema_decay=args.ema_decay, ema_end=args.ema_end,
    )
    loss_cfg = LossConfig(objective=args.objective, prediction=args.prediction_weight,
                          prediction_targets=args.prediction_targets, task=args.task_weight)
    loader_options = dict(
        batch_size=args.batch_size, workers=args.workers, prefetch_factor=args.prefetch_factor,
        pin_memory=torch.device(args.device).type == "cuda" and bool(args.pin_memory),
        modalities=cfg.modalities, history_steps=cfg.history_steps,
        prediction_targets=loss_cfg.prediction_targets,
    )

    gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    devices = [dict(device=f"cuda:{index}", name=torch.cuda.get_device_name(index))
               for index in range(gpu_count)]
    print(json.dumps(dict(event="visible_gpus", count=gpu_count, devices=devices,
                          cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"))), flush=True)

    torch.set_num_threads(args.cpu_threads)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    index_options = dict(index_cache=args.index_cache or None, workers=args.workers, progress=True, task=task)
    if args.manifest:
        rows = filter_manifest(json.loads(Path(args.manifest).read_text()), **index_options)
    else:
        rows = build_manifest(args.data_root, **index_options)
    rows = _limit_patients(rows, args.limit)
    manifest = json.dumps(rows, sort_keys=True, ensure_ascii=False)
    manifest_hash = hashlib.sha256(manifest.encode()).hexdigest()
    image_timeline_dir = args.image_timeline_dir or None
    generator = torch.Generator().manual_seed(args.seed)

    def load_dataset(split):
        return MIMICPatientTrajectories(rows, split, args.image_size, prevalidated=True,
                                       image_timeline_dir=image_timeline_dir, patient_cache=args.patient_cache,
                                       modalities=cfg.modalities, task=task, history_steps=cfg.history_steps)

    if args.prepare_patient_cache:
        torch.set_num_threads(1)
        for split in ("train", "val", "test"):
            load_dataset(split).prepare_cache(args.workers)
        return

    def load_split(split):
        training = split == "train"
        return make_data_loader(load_dataset(split), shuffle=training, generator=generator,
                                bucket_batches=training and bool(args.bucket_batches), **loader_options)

    train_loader = load_split("train")
    print(json.dumps(dict(event="train_dataloader", task=task.name, device=args.device,
                          batches=len(train_loader))), flush=True)
    val_loader = load_split("val")

    epoch_batches = len(train_loader) if args.max_steps is None else min(len(train_loader), args.max_steps)
    steps_per_epoch = math.ceil(epoch_batches / args.gradient_accumulation_steps)
    total_steps = max(1, args.epochs * steps_per_epoch)

    model = WorldModelJEPA(cfg, loss_cfg, num_labels=task.num_labels).to(args.device)
    optimizer = torch.optim.AdamW(model.trainable_parameters(), lr=args.lr, weight_decay=args.weight_decay)
    metadata = dict(kind=JOINT_CHECKPOINT_KIND, task=task.name, model_config=asdict(cfg), loss_config=asdict(loss_cfg),
                    image_size=args.image_size, manifest_sha256=manifest_hash)
    output = Path(args.output)
    best_path = output / "best.pt"
    last_path = output / "last.pt"
    output.mkdir(parents=True, exist_ok=True)
    start_epoch, global_step, best = 1, 0, None
    if args.resume:
        resume_path = Path(args.resume)
        checkpoint = torch.load(resume_path, map_location="cpu")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        generator.set_state(checkpoint["loader_rng"])
        torch.set_rng_state(checkpoint["torch_rng"])
        if "cuda_rng" in checkpoint and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
        start_epoch, global_step = checkpoint["epoch"] + 1, checkpoint["global_step"]
        source_best, best, best_checkpoint = resume_best_checkpoint(resume_path, checkpoint)
        if best is not None and source_best.resolve() != best_path.resolve():
            link_checkpoint(source_best, best_path)
        del checkpoint, best_checkpoint

    (output / "manifest.json").write_text(manifest + "\n")
    for epoch in range(start_epoch, args.epochs + 1):
        train_metrics, steps = run_epoch(
            model, train_loader, optimizer=optimizer, grad_clip=args.grad_clip,
            gradient_accumulation_steps=args.gradient_accumulation_steps, max_steps=args.max_steps,
            global_step=global_step, total_steps=total_steps, desc=f"Train {epoch}/{args.epochs}",
        )
        global_step += steps
        validation, _ = run_epoch(model, val_loader, desc=f"Val {epoch}/{args.epochs}")
        score = validation_mean_f1_auroc(validation)
        improved = score is not None and (best is None or score > best)
        if improved:
            best = score
        record = dict(epoch=epoch, optimizer_steps=steps, global_step=global_step,
                      selection_metric=BEST_EPOCH_METRIC, validation_score=score,
                      train=train_metrics, validation=validation)
        with (output / "metrics.jsonl").open("a") as handle:
            handle.write(json.dumps(record, allow_nan=False) + "\n")
        checkpoint = dict(**metadata, image_timeline_dir=image_timeline_dir, model=model.state_dict(), epoch=epoch,
                          global_step=global_step, best_val_score=best, metrics=record,
                          optimizer=optimizer.state_dict(), loader_rng=generator.get_state(),
                          torch_rng=torch.get_rng_state())
        if torch.device(args.device).type == "cuda":
            checkpoint["cuda_rng"] = torch.cuda.get_rng_state_all()
        save_epoch_checkpoint(checkpoint, last_path, best_path if improved else None)
        print(json.dumps(record, allow_nan=False), flush=True)

    if args.evaluate:
        del train_loader, optimizer
        model.zero_grad(set_to_none=True)
        evaluation_path = best_path if best is not None else last_path
        if best is None and args.resume and not last_path.is_file():
            evaluation_path = Path(args.resume)
        checkpoint = torch.load(evaluation_path, map_location="cpu")
        model.load_state_dict(checkpoint["model"])
        del checkpoint
        test_loader = load_split("test")
        for split, loader in (("val", val_loader), ("test", test_loader)):
            metrics, _ = run_epoch(model, loader, desc=split.capitalize())
            (output / f"{split}_metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
            print(json.dumps({"split": split, **metrics}, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
