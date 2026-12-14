"""Is a run that trains the model's weights the same when its trained copy is spread over several GPUs (published
baselines on Qwen3-8B, 14 Dec)?

    python scripts/check_spread.py configs/published-baselines-check/il17-topk-distil-fresh-b1-lr1e-05-check-on1-K3584-s42.yaml --devices 4

From identical weights and one batch: the loss and every parameter's gradient with the copy on one card, the same
again on one card (what a single card differs from itself by), and with the copy spread. Then ``--steps`` updates
of each, with the optimiser of the config, comparing the weights. Written to ``--out`` as JSON.
"""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch

from lsae.build import build_trainable
from lsae.config import RunConfig, load_config
from lsae.data.tokens import TokenStore, training_order
from lsae.run import load_model


def build(cfg: RunConfig, model, devices: int, batches):
    d = cfg.to_dict()
    d["trainable"]["student_devices"] = devices
    one = RunConfig.model_validate(d)
    torch.manual_seed(cfg.run.seed)
    mask = build_trainable(one, model).to(cfg.run.device)
    mask.prepare(batches[:2])
    return mask


def gradients(mask, batch) -> tuple[float, dict]:
    mask.zero_grad(set_to_none=True)
    out = mask.training_step(batch)
    out.task_loss.backward()
    return float(out.task_loss), {n: p.grad.detach().to("cuda:0").clone() for n, p in mask.named_parameters() if p.grad is not None}


def compare(a: dict, b: dict) -> dict:
    worst, total_a, total_d, identical = 0.0, 0.0, 0.0, 0
    for name in a:
        d = (a[name] - b[name]).double()
        na = a[name].double().norm().item()
        total_a += na ** 2
        total_d += d.norm().item() ** 2
        identical += int(torch.equal(a[name], b[name]))
        worst = max(worst, d.norm().item() / max(na, 1e-30))
    return {"parameters": len(a), "bitwise_identical": identical, "relative_difference_of_the_whole_gradient": (total_d / total_a) ** 0.5,
            "largest_relative_difference_of_one_parameter": worst}


FUSED, CLIP = True, "torch"     # set by --variant


def train(mask, cfg, batches, steps: int) -> tuple[list[float], dict]:
    from lsae.training.loop import clip_gradients

    optimizer = torch.optim.Adam(mask.param_groups(cfg.optim.lr), lr=cfg.optim.lr, betas=tuple(cfg.optim.betas), eps=cfg.optim.eps,
                                 **({"fused": True} if FUSED else {}))
    losses = []
    for batch in batches[:steps]:
        optimizer.zero_grad(set_to_none=True)
        out = mask.training_step(batch)
        out.task_loss.backward()
        if CLIP == "config":
            (clip_gradients if cfg.optim.clip == "placement_free" else torch.nn.utils.clip_grad_norm_)(mask.parameters(), cfg.optim.max_grad_norm)
        elif CLIP == "torch":
            torch.nn.utils.clip_grad_norm_(mask.parameters(), cfg.optim.max_grad_norm)
        elif CLIP == "ours":
            clip_gradients(mask.parameters(), cfg.optim.max_grad_norm)
        optimizer.step()
        losses.append(float(out.task_loss))
    return losses, {n: p.detach().to("cuda:0").clone() for n, p in mask.named_parameters()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--devices", type=int, default=4)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--out", type=Path, default=Path("logs/check-spread.json"))
    parser.add_argument("--variant", default="fused+torch", help="<fused|plain>+<torch|ours|none>: Adam's step and the clipping")
    args = parser.parse_args()
    global FUSED, CLIP
    FUSED, CLIP = args.variant.split("+")[0] == "fused", args.variant.split("+")[1]
    cfg = load_config(args.config)
    store = TokenStore(cfg.data.token_file)
    rows = store.train_rows(cfg.data)
    order = training_order(rows.shape[0], cfg.data.batch_contexts * (args.steps + 2), cfg.data.order_seed)
    batches = [torch.from_numpy(np.stack([rows[i] for i in order[j:j + cfg.data.batch_contexts]]).astype(np.int64)).to(cfg.run.device)
               for j in range(0, len(order), cfg.data.batch_contexts)]
    model = load_model(cfg.model.name, cfg.run.device, cfg.model.dtype)
    result = {"config": str(args.config), "devices": args.devices, "gpus_visible": torch.cuda.device_count(), "variant": args.variant}

    one = build(cfg, model, 1, batches)
    loss_a, grad_a = gradients(one, batches[0])
    loss_b, grad_b = gradients(one, batches[0])
    result["one_card_twice"] = {"loss": [loss_a, loss_b], **compare(grad_a, grad_b)}
    del grad_b
    spread = build(cfg, model, args.devices, batches)
    result["where"] = sorted({str(p.device) for p in spread.student.parameters()})
    same_start = all(torch.equal(p.to("cuda:0"), q.to("cuda:0")) for p, q in zip(one.student.parameters(), spread.student.parameters()))
    loss_c, grad_c = gradients(spread, batches[0])
    result["one_card_against_spread"] = {"same_starting_weights": same_start, "loss": [loss_a, loss_c], **compare(grad_a, grad_c)}
    del grad_a, grad_c
    print(json.dumps(result, indent=1), flush=True)

    # the same updates: one card, one card again from the same start, and spread
    start = copy.deepcopy(one.student.state_dict())
    losses_1, weights_1 = train(one, cfg, batches, args.steps)
    one.student.load_state_dict(start)
    losses_2, weights_2 = train(one, cfg, batches, args.steps)
    losses_s, weights_s = train(spread, cfg, batches, args.steps)

    def moved(a: dict, b: dict) -> float:
        num = sum((a[n].double() - b[n].double()).pow(2).sum().item() for n in a)
        den = sum((a[n].double() - start[n.removeprefix("student.")].to("cuda:0").double()).pow(2).sum().item() for n in a)
        return (num / den) ** 0.5

    result["after_updates"] = {"steps": args.steps, "loss_one_card": losses_1, "loss_one_card_again": losses_2, "loss_spread": losses_s,
                               "weights_apart_over_distance_moved": {"one_card_twice": moved(weights_1, weights_2), "one_card_against_spread": moved(weights_1, weights_s)},
                               "largest_loss_difference": {"one_card_twice": max(abs(x - y) / x for x, y in zip(losses_1, losses_2)),
                                                           "one_card_against_spread": max(abs(x - y) / x for x, y in zip(losses_1, losses_s))}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result["after_updates"], indent=1))


if __name__ == "__main__":
    main()
