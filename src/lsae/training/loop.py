"""The one training loop.

Each step: the trainable computes its task loss and reports its counts; the objective
turns the counts into a penalty with the coefficients as they stand; one optimiser
step; then the objective updates its coefficients from the same batch's hard counts.
"""

import dataclasses
import itertools
import math
import time
from pathlib import Path

import numpy as np
import torch

from lsae.build import build_objective, build_trainable
from lsae.config import RunConfig
from lsae.data import fused
from lsae.data.activations import ActivationSource, MultiSiteSource, TokenSource
from lsae.data.tokens import context_order, training_order
from lsae.toy import ToySource
from lsae.training.runlog import RunDir


@torch.no_grad()
def clip_gradients(parameters, max_norm: float) -> torch.Tensor:
    """``torch.nn.utils.clip_grad_norm_`` for parameters that may sit on several cards, with one arithmetic whatever
    the placement: each parameter's squared norm is taken where the parameter is, the squares are summed in the
    parameters' order on one device, and every gradient is scaled by the same number. (PyTorch's own version sums
    card by card, so a model spread over cards is clipped by a total that differs in its last bits, and Adam turns
    that into different updates within a few steps.) Returns the norm before clipping."""
    grads = [p.grad for p in parameters if p.grad is not None]
    if not grads:
        return torch.tensor(0.0)
    home = grads[0].device
    squares = torch.stack([g.detach().double().pow(2).sum().to(home) for g in grads])
    total = squares.sum().sqrt().float()
    scale = float(torch.clamp(max_norm / (total + 1e-6), max=1.0))
    if scale < 1.0:
        for g in grads:
            g.mul_(scale)
    return total


def lr_factor(step: int, n_steps: int, warmup_steps: int, min_factor: float) -> float:
    """Linear warm-up to 1 over ``warmup_steps``, then a half cosine down to ``min_factor``."""
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, n_steps - warmup_steps)
    return min_factor + (1.0 - min_factor) * 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))


def train(cfg: RunConfig, model, train_tokens: np.ndarray, run: RunDir, val_tokens: np.ndarray | None = None,
          probe_tokens: np.ndarray | None = None):
    """Train one trainable under one objective. Returns (trainable, objective, summary). ``val_tokens``: the rows a
    neuron mask scores at the fractions of training in ``log.validate_at``. ``probe_tokens``: the fixed batch a run
    with ``log.probe`` measures itself on (``lsae.training.probe``)."""
    torch.manual_seed(cfg.run.seed)
    device = cfg.run.device
    trainable = build_trainable(cfg, model).to(device)
    objective = build_objective(cfg.objective)
    section = cfg.trainable
    if not cfg.is_toy:
        full_order = context_order(train_tokens.shape[0], cfg.data.order_seed)
        order = training_order(train_tokens.shape[0], cfg.optim.train_contexts, cfg.data.order_seed)

    # Scales and thresholds are set from the first batches of the training stream,
    # which are then trained on like any others.
    if cfg.is_toy:
        source = ToySource(model, cfg.data.steps, device)
        trainable.fit_scales([source.batch])
    elif section.kind == "dictionary":
        source = ActivationSource(model, cfg.site, train_tokens, cfg.data.batch_contexts,
                                  cfg.data.drop_first_position, device, order=order,
                                  cache=cfg.data.activation_cache, with_tokens=section.divergence is not None)
        if section.divergence is not None:
            trainable.attach_model(model, cfg.site, first=1 if cfg.data.drop_first_position else 0)
        if cfg.run.init_from is not None:
            # another run's dictionary, scales and thresholds included: nothing is fitted again
            state = torch.load(Path(cfg.run.init_from) / "checkpoint.pt", map_location=device, weights_only=True)
            trainable.load_from(state["trainable"])
        else:
            n_scale = section.normalise.batches if section.normalise.kind != "none" else 0
            n_calibrate = section.calibration.batches if section.calibration is not None else 0
            first = list(itertools.islice(iter(source), max(n_scale, n_calibrate)))
            trainable.fit_scales(first[:n_scale])
            trainable.calibrate(first[:n_calibrate])
            del first
    elif cfg.run.init_from is not None and section.kind != "neuron_mask":
        raise ValueError("run.init_from starts a dictionary or a neuron mask from a checkpoint; other trainables cannot use it")
    elif section.kind == "clt":
        source = MultiSiteSource(model, train_tokens, cfg.data.batch_contexts, cfg.data.drop_first_position,
                                 device, order=order)
        n_scale = section.normalise.batches if section.normalise.kind != "none" else 0
        trainable.fit_scales(list(itertools.islice(iter(source), n_scale)))
    else:
        # A mask is calibrated on the head of the stream even when it is not trained at all.
        source = TokenSource(train_tokens, cfg.data.batch_contexts, device, order=order)
        source.reader = "fused" if fused.covers(model) else "hooks"  # which pass the mask will run the model with
        if cfg.run.init_from is not None:
            # another run's mask, its off values and scales included: nothing is calibrated again
            state = torch.load(Path(cfg.run.init_from) / "checkpoint.pt", map_location=device, weights_only=True)
            trainable.load_mask(state["trainable"])
        else:
            if section.calibration_contexts is not None:
                # the calibration set given in contexts: whole batches and one smaller last batch
                n, size = section.calibration_contexts, cfg.data.batch_contexts
                head = list(TokenSource(train_tokens, size, device, order=full_order[:n - n % size]))
                if n % size:
                    head += list(TokenSource(train_tokens, n % size, device, order=full_order[n - n % size:n]))
                trainable.prepare(head)
            else:
                n_head = max(section.calibration_batches, getattr(section.mask, "greedy_batches", 0))
                head = full_order[:n_head * cfg.data.batch_contexts]
                trainable.prepare(list(TokenSource(train_tokens, cfg.data.batch_contexts, device, order=head)))

    optim = cfg.optim
    n_steps = len(source) // optim.accumulate
    if n_steps > 0:  # an untrained baseline has no steps and may have nothing to train
        groups = trainable.param_groups(optim.lr) if hasattr(trainable, "param_groups") else trainable.parameters()
        if optim.matrix_optimizer == "muon":
            from lsae.training import muon
            optimizer = muon.build(list(groups), tuple(optim.betas), optim.eps,
                                   matrix_ndim=3 if section.kind == "neuron_mask" else 2)  # one matrix a layer, stacked
        else:
            optimizer = torch.optim.Adam(groups, lr=optim.lr, betas=tuple(optim.betas), eps=optim.eps, **({"fused": True} if optim.fused else {}))
    max_norm = optim.max_grad_norm if optim.max_grad_norm is not None else float("inf")
    tail_start = n_steps - max(1, n_steps // 10)
    tail = {term.name: [] for term in objective.terms}
    tokens_seen = 0
    started = time.time()
    validate_after = {max(1, round(f * n_steps)) for f in cfg.log.validate_at} if n_steps > 0 else set()
    validation = []
    snapshot_after = {round(f * n_steps) for f in cfg.log.snapshot_at}
    if 0 in snapshot_after:
        run.save_snapshot(0, checkpoint(cfg, trainable, objective))
    probe = None
    if cfg.log.probe is not None:
        from lsae.training.probe import Probe, reference_kept

        reference = None
        if cfg.log.probe.reference is not None:
            reference = reference_kept(cfg.log.probe.reference, model, probe_tokens, device, trainable.first)
        probe = Probe(cfg, model, trainable, objective, probe_tokens, run.path, n_steps,
                      train_rows=train_tokens[:2000], reference_kept=reference)
        probe.measure(0)

    for step, batch in enumerate(_grouped(source, optim.accumulate)):
        constant = optim.schedule == "constant"
        if optim.schedule == "two_phase":
            factor = (min(1.0, (step + 1) / optim.warmup_steps) if optim.warmup_steps else 1.0) if step < n_steps // 3 else optim.lr_after / optim.lr
        else:
            factor = 1.0 if constant else lr_factor(step, n_steps, optim.warmup_steps, optim.min_lr_factor)
        lr = optim.lr * factor
        for group in optimizer.param_groups:
            group["lr"] = group.get("base_lr", optim.lr) * factor

        logged = step % cfg.log.every_steps == 0 or step == n_steps - 1
        if hasattr(trainable, "diagnose"):
            trainable.diagnose = logged  # what is only worth computing for the log
        if isinstance(batch, list):  # gradients of several batches summed into one step
            optimizer.zero_grad(set_to_none=True)
            out, penalty, loss = _accumulated(trainable, objective, batch)
        else:
            out = trainable.training_step(batch)
            penalty = objective.loss(out.counts).to(out.task_loss.device)
            loss = out.task_loss + penalty + out.aux_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
        if hasattr(trainable, "before_optimizer_step"):
            trainable.before_optimizer_step()  # a gradient the trainable corrects itself (the hybrid gate's projection)
        if optim.clip == "placement_free":
            grad_norm = clip_gradients(trainable.parameters(), max_norm)
        else:
            grad_norm = torch.nn.utils.clip_grad_norm_(trainable.parameters(), max_norm)
        if probe is not None:
            probe.before_update(step)
        if optim.consistency_scaled:
            before = [p.detach().clone() for group in optimizer.param_groups for p in group["params"]]
        optimizer.step()
        if optim.consistency_scaled:
            _scale_by_consistency(optimizer, before, tuple(optim.betas))
        trainable.after_optimizer_step()
        objective.update(out.counts)

        tokens_seen += out.n_tokens or batch.x_in.shape[0]
        if step >= tail_start:
            for term in objective.terms:
                tail[term.name].append(term.controller.value)
        if logged:
            row = {
                "step": step,
                "tokens": tokens_seen,
                "loss": loss.item(),
                "task_loss": out.task_loss.item(),
                "penalty": float(penalty),
                "aux_loss": out.aux_loss.item(),
                "lr": lr,
                "grad_norm": float(grad_norm),
                **out.metrics,
                **objective.log(),
                **trainable.pop_window_stats(),
                "seconds": time.time() - started,
            }
            if hasattr(trainable, "threshold"):
                row["threshold_mean"] = trainable.threshold.mean().item()
            if hasattr(trainable, "global_threshold"):
                row["global_threshold"] = float(trainable.global_threshold)
            if hasattr(trainable, "inference_threshold"):
                row["inference_threshold"] = float(trainable.inference_threshold)
            if hasattr(trainable, "log_state"):
                row.update(trainable.log_state())
            run.log(row)
        if probe is not None:
            probe.observe(out.metrics.get("kl", float(out.task_loss)))
            probe.after_update(step, {"train_penalty": float(penalty), "learning_rate": lr, "gradient_norm": float(grad_norm),
                                      "multiplier": objective.terms[0].controller.value if objective.terms else None})
        if step + 1 in validate_after:
            validation.append(_validate(cfg, model, trainable, val_tokens, step + 1))
        every = cfg.log.checkpoint_every_steps
        if every is not None and (step + 1) % every == 0:
            run.save_checkpoint(checkpoint(cfg, trainable, objective))
        if step + 1 in snapshot_after:
            run.save_snapshot(step + 1, checkpoint(cfg, trainable, objective))

    stats = objective.summary()
    for count, values in tail.items():
        if values:  # a run of zero steps has no tail
            stats[count]["mean_last_10pct"] = sum(values) / len(values)
    summary = {
        "steps": n_steps,
        "tokens": tokens_seen,
        "train_seconds": time.time() - started,
        "activation_reader": source.reader,
        "trained_parameters": sum(p.numel() for p in trainable.parameters() if p.requires_grad),
        "peak_memory_gb": torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else None,
        "objective": stats,
    }
    if probe is not None:
        summary["probe"] = probe.close()
    if validation:
        summary["validation"] = validation
    return trainable, objective, summary


@torch.no_grad()
def _scale_by_consistency(optimizer, before: list, betas: tuple[float, float]) -> None:
    """Shrink the step Adam has just taken, parameter by parameter, by |m| / sqrt(v) with both bias-corrected: 1 for
    a gradient that always points the same way, near 0 for one that flips from batch to batch."""
    index = 0
    for group in optimizer.param_groups:
        for p in group["params"]:
            state = optimizer.state.get(p)
            if state:
                t = int(state["step"])
                m = state["exp_avg"] / (1 - betas[0] ** t)
                v = state["exp_avg_sq"] / (1 - betas[1] ** t)
                ratio = (m.abs() / v.sqrt().clamp_min(1e-30)).clamp(max=1.0)
                p.copy_(before[index] + (p - before[index]) * ratio)
            index += 1


def _grouped(source, accumulate: int):
    """The source's batches one at a time, or in lists of ``accumulate`` for one step each."""
    if accumulate == 1:
        yield from source
        return
    group = []
    for batch in source:
        group.append(batch)
        if len(group) == accumulate:
            yield group
            group = []


def _accumulated(trainable, objective, batches: list):
    """One step's gradient as the mean over ``batches`` (of equal size), each backpropagated in turn; the output
    merged so that the multiplier sees every token's count, and the step's loss for the log."""
    from lsae.objectives.objective import Count

    outs, total, penalties = [], 0.0, 0.0
    for batch in batches:
        out = trainable.training_step(batch)
        penalty = objective.loss(out.counts).to(out.task_loss.device)
        loss = (out.task_loss + penalty + out.aux_loss) / len(batches)
        loss.backward()
        total += float(loss)
        penalties += float(penalty) / len(batches)
        outs.append(out)
    counts = {name: Count(ste=torch.cat([o.counts[name].ste.detach() for o in outs]),
                          hard=torch.cat([o.counts[name].hard for o in outs])) for name in outs[0].counts}
    metrics = {key: sum(o.metrics[key] for o in outs) / len(outs) for key in outs[0].metrics}
    task = torch.stack([o.task_loss.detach() for o in outs]).mean()
    aux = torch.stack([o.aux_loss.detach() for o in outs]).mean()
    merged = dataclasses.replace(outs[0], task_loss=task, aux_loss=aux, counts=counts, metrics=metrics,
                                 n_tokens=sum(o.n_tokens for o in outs))
    return merged, penalties, torch.tensor(total)


def _validate(cfg: RunConfig, model, trainable, val_tokens: np.ndarray, step: int) -> dict:
    """A neuron mask's KL and count on the validation rows, at the gate it trains with."""
    from lsae.evaluation.mask import evaluate_mask

    scored = evaluate_mask(model, trainable, val_tokens, cfg.eval.batch_contexts, cfg.data.drop_first_position, cfg.run.device)
    return {"step": step, "contexts": int(val_tokens.shape[0]), "kl": scored["kl"], "active": scored["active"]}


def checkpoint(cfg: RunConfig, trainable, objective) -> dict:
    return {"config": cfg.to_dict(), "trainable": trainable.state_dict(), "objective": objective.state()}
