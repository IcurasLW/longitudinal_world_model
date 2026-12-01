"""Repeatable target-state evaluation and optional legacy task metrics."""
import itertools

import numpy as np
import torch
from torch.nn import functional as F
from tqdm import tqdm

from .jepa import distance
from .batching import collate_modalities, is_modality_batch, num_samples
from .history import HistoryBatch, HistoryCollator, collate_history


@torch.no_grad()
def evaluate_loss(jepa, trajectories, device="cpu", *, seed=43, progress=False,
                  desc="Self-supervised validation", total=None, parallel=True, rollout_batch_size=8,
                  batch_size=4):
    """Evaluate the training objective with repeatable targets and no updates.

    Recreate the sampling RNG for every evaluation so epochs share the same
    history/target selections. Keep batching fixed for comparable regularization.
    Each source item may be a trajectory or a pre-collated trajectory batch.
    """
    jepa.eval()
    if batch_size < 1:
        raise ValueError("Evaluation batch size must be positive")
    generator = torch.Generator().manual_seed(seed)
    totals, count = {}, 0
    def pack(values):
        if jepa.loss_cfg.objective == "masked_history":
            return collate_history(values, jepa.cfg, jepa.loss_cfg, generator=generator)
        return collate_modalities(values) if isinstance(values[0], dict) else values

    def batches():
        pending = []
        for item in trajectories:
            if item is None or (isinstance(item, dict) and not item):
                continue
            if isinstance(item, HistoryBatch):
                if pending:
                    yield pack(pending)
                    pending = []
                yield item
                continue
            if isinstance(item, (list, tuple)) or is_modality_batch(item):
                if pending:
                    yield pack(pending)
                    pending = []
                if item:
                    yield item
            else:
                pending.append(item)
                if len(pending) == batch_size:
                    yield pack(pending)
                    pending = []
        if pending:
            yield pack(pending)

    iterator = tqdm(batches(), total=total, desc=desc, unit="batch",
                    dynamic_ncols=True, mininterval=1.0, disable=not progress)
    for batch in iterator:
        # JEPA moves the sampled history and target, leaving unused futures on CPU.
        if jepa.loss_cfg.objective == "masked_history" and not isinstance(batch, HistoryBatch):
            batch = collate_history(batch, jepa.cfg, jepa.loss_cfg, generator=generator)
        result = jepa(batch, generator=generator, parallel=parallel, rollout_batch_size=rollout_batch_size)
        for name, value in {"total": result["loss"], **result["losses"]}.items():
            totals[name] = totals.get(name, 0.0) + num_samples(batch) * float(value)
        count += num_samples(batch)
        del result
    if not count:
        raise ValueError("Validation requires at least one trajectory")
    return dict(n=count, **{name: value / count for name, value in totals.items()})


def binary_metrics(labels, logits):
    """Binary scores; macro F1 averages classes 0/1 at probability >= 0.5."""
    from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
    if not labels:
        return dict(n=0, auroc=None, auprc=None, bce=None, brier=None, macro_f1=None)
    y = np.asarray(labels, dtype=np.float64)
    x = np.asarray(logits, dtype=np.float64)
    p = 1 / (1 + np.exp(-np.clip(x, -80, 80)))
    both_classes = len(np.unique(y)) == 2
    return dict(n=len(y), positives=int(y.sum()),
                auroc=float(roc_auc_score(y, p)) if both_classes else None,
                auprc=float(average_precision_score(y, p)) if both_classes else None,
                bce=float((np.logaddexp(0, x) - y * x).mean()),
                brier=float(np.square(p - y).mean()),
                macro_f1=float(f1_score(y, p >= 0.5, labels=[0, 1], average="macro", zero_division=0)))


def classification_metrics(labels, logits):
    if not labels or np.ndim(labels) == 1:
        return binary_metrics(labels, logits)

    from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
    y = np.asarray(labels, dtype=np.float64)
    x = np.asarray(logits, dtype=np.float64)
    p = 1 / (1 + np.exp(-np.clip(x, -80, 80)))
    both_classes = y.any(axis=0) & ~y.all(axis=0)
    valid = int(both_classes.sum())
    return dict(n=len(y), positives=int(y.sum()), auroc_labels=valid,
                auroc=float(roc_auc_score(y[:, both_classes], x[:, both_classes])) if valid else None,
                auprc=float(average_precision_score(y[:, both_classes], x[:, both_classes])) if valid else None,
                bce=float((np.logaddexp(0, x) - y * x).mean()),
                brier=float(np.square(p - y).mean()),
                macro_f1=float(f1_score(y, p >= 0.5, average="macro", zero_division=0)))


@torch.no_grad()
def event_risks(model, prior, event, label):
    """Same prior/time/outcome/head for empty, singleton and pair subsets.

    Only real arrivals are eligible; inferred modalities never enter as new data.
    Returns realized losses and finite differences; population means, not each
    individual's noisy difference, estimate average update utility.
    """
    was_training = model.training
    model.eval()
    try:
        # Replayed IDs and empty record groups are not additional observations.
        event = model.filter_event(prior, event)
        names = sorted(event.observations)
        subsets = [subset for n in range(min(2, len(names)) + 1) for subset in itertools.combinations(names, n)]
        outputs = model.assimilate_many([prior]*len(subsets), [event.subset(s) for s in subsets])
        risks = {}
        for subset, out in zip(subsets, outputs):
            logit = model.predict(out.posterior)
            risk = F.binary_cross_entropy_with_logits(logit, logit.new_tensor([label]))
            risks[subset] = float(risk)
        gains = {m: risks[()] - risks[(m,)] for m in names}
        interactions = {f"{a}+{b}": risks[(a,)] + risks[(b,)] - risks[(a, b)] - risks[()]
                        for a, b in itertools.combinations(names, 2)}
        conditional = {f"{b}|{a}": risks[(a,)] - risks[tuple(sorted((a, b)))]
                       for a in names for b in names if a != b}
        return dict(gains=gains, interactions=interactions, conditional_gains=conditional)
    finally:
        model.train(was_training)


@torch.no_grad()
def evaluate(jepa, trajectories, device="cpu", controlled=True, interactions=False, future=True,
             *, progress=False, desc="Evaluate", total=None, batch_size=4, rollout_batch_size=8, seed=43):
    """Evaluate the configured objective without changing templates or EMA.

    Target-state pretraining samples fixed history/target pairs. Legacy
    masked-history checkpoints support independent per-event hidden anchors.
    """
    jepa.eval()
    if batch_size < 1 or rollout_batch_size < 1:
        raise ValueError("Evaluation batch sizes must be positive")
    if jepa.loss_cfg.objective == "target_state":
        return dict(objective="target_state", classification_enabled=False, task={},
                    self_supervised=evaluate_loss(jepa, trajectories, device, seed=seed,
                        progress=progress, desc=desc, batch_size=batch_size,
                        total=(total + batch_size - 1) // batch_size if total is not None else None,
                        rollout_batch_size=rollout_batch_size),
                    future_anchor_by_min_hours={})
    if (isinstance(getattr(trajectories, "collate_fn", None), HistoryCollator)
            or isinstance(trajectories, (list, tuple)) and trajectories and isinstance(trajectories[0], HistoryBatch)):
        if interactions:
            raise ValueError("Interaction diagnostics require the legacy Event evaluation input")
        totals, count = {}, 0
        groups = {name: ([], []) for name in ("all", "natural_missing", "all_modalities_ever_observed")}
        for batch in tqdm(trajectories, desc=desc, unit="batch", disable=not progress):
            if not isinstance(batch, HistoryBatch):
                continue
            result = jepa(batch, rollout_batch_size=rollout_batch_size)
            size = len(batch)
            for name, value in {"total": result["loss"], **result["losses"]}.items():
                totals[name] = totals.get(name, 0.0) + size * float(value)
            count += size
            if result["logits"] is not None:
                labels, logits = batch.labels.cpu(), result["logits"].cpu()
                known = torch.isfinite(labels)
                complete = batch.teacher.present.cpu().any(dim=1).all(dim=-1)
                for name, keep in (("all", known), ("natural_missing", known & ~complete),
                                   ("all_modalities_ever_observed", known & complete)):
                    groups[name][0].extend(labels[keep].tolist())
                    groups[name][1].extend(logits[keep].tolist())
        if count == 0:
            raise ValueError("Evaluation requires at least one patient")
        return dict(objective="masked_history", classification_enabled=jepa.loss_cfg.task > 0,
                    task={name: binary_metrics(*values) for name, values in groups.items()} if jepa.loss_cfg.task > 0 else {},
                    self_supervised=dict(n=count, **{name: value / count for name, value in totals.items()}),
                    future_anchor_by_min_hours={})
    future = future and bool(jepa.loss_cfg.rollout_horizons_hours)
    classification = jepa.loss_cfg.task > 0
    model, teacher = jepa.online, jepa.target
    groups = {k: ([], []) for k in ("all", "natural_missing", "all_modalities_ever_observed")} if classification else {}
    anchor = {m: [] for m in model.cfg.modalities}
    prior_anchor = {m: [] for m in model.cfg.modalities}
    gains = []
    interaction_values = {}
    representation = []
    horizons = {str(h): [] for h in jepa.loss_cfg.rollout_horizons_hours}
    def batched_outputs():
        source = iter(trajectories)
        while True:
            batch = list(itertools.islice(source, batch_size))
            if not batch:
                return
            batch = [t.to(device, non_blocking=torch.device(device).type == "cuda") for t in batch]
            steps = model.forward_many(batch)
            targets = teacher.forward_many(batch) if controlled or future else [None]*len(batch)
            yield from zip(batch, steps, targets)

    if total is None and hasattr(trajectories, "__len__"):
        total = len(trajectories)
    iterator = tqdm(batched_outputs(), total=total, desc=desc, unit="patient",
                    dynamic_ncols=True, mininterval=1.0, disable=not progress)
    for trajectory, steps, teacher_steps in iterator:
        measured = set()
        for i, event in enumerate(trajectory.events):
            out = steps[i]
            measured.update(out.encoded)
            if controlled:
                names = list(out.encoded)
                hidden_steps = model.assimilate_many([out.prior]*len(names),
                                                     [event.subset(set(names)-{m}) for m in names])
                for name, hidden_step in zip(names, hidden_steps):
                    hidden = hidden_step.posterior
                    target = teacher_steps[i].encoded[name]
                    anchor[name].append(float(distance(jepa.anchor_heads[name](hidden.modalities[name]), target)))
                    prior_anchor[name].append(float(distance(jepa.anchor_heads[name](out.prior.modalities[name]), target)))
            if classification and out.encoded and trajectory.label is not None:
                label = out.prior.patient.new_tensor([trajectory.label])
                before = F.binary_cross_entropy_with_logits(model.predict(out.prior), label)
                after = F.binary_cross_entropy_with_logits(model.predict(out.posterior), label)
                gains.append(float(before - after))
                if interactions:
                    for kind, values in event_risks(model, out.prior, event, trajectory.label).items():
                        for key, value in values.items():
                            interaction_values.setdefault(kind + "/" + key, []).append(value)
            state = out.posterior
            representation.append(state.patient.mean(1).cpu())
        future_tasks = []
        for i, step in enumerate(steps) if future else ():
            for h in jepa.loss_cfg.rollout_horizons_hours:
                j = next((j for j in range(i + 1, len(steps))
                          if trajectory.events[j].time >= step.posterior.time + h), None)
                if j is not None:
                    future_tasks.append((step.posterior, trajectory.events[j].time, j, h))
        for start in range(0, len(future_tasks), rollout_batch_size):
            tasks = future_tasks[start:start+rollout_batch_size]
            predictions = model.propagate_many([s for s, _, _, _ in tasks], [t for _, t, _, _ in tasks])
            for predicted, (_, _, j, h) in zip(predictions, tasks):
                for name, target in teacher_steps[j].encoded.items():
                    horizons[str(h)].append(float(distance(jepa.anchor_heads[name](predicted.modalities[name]), target)))
        if classification and trajectory.label is not None:
            logit = float(model.predict(state))
            group = ("natural_missing" if measured != set(model.cfg.modalities)
                     else "all_modalities_ever_observed")
            for name in ("all", group):
                groups[name][0].append(trajectory.label)
                groups[name][1].append(logit)

    def summary(values):
        return dict(n=len(values), mean=float(np.mean(values)) if values else None)

    features = torch.cat(representation) if representation else torch.zeros(0, model.cfg.dim)
    return dict(classification_enabled=classification,
                task={k: binary_metrics(*v) for k, v in groups.items()},
                controlled_hidden_anchor={m: summary(v) for m, v in anchor.items()},
                before_arrival_anchor={m: summary(v) for m, v in prior_anchor.items()},
                future_anchor_by_min_hours={h: summary(v) for h, v in horizons.items()},
                realized_fixed_time_update_gain=summary(gains),
                realized_interactions={k: summary(v) for k, v in interaction_values.items()},
                patient_feature_std=float(features.std(dim=0, unbiased=False).mean()) if len(features) else None,
                distance="mean squared distance between L2-normalized compact tokens")
