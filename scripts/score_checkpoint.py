"""Score a trained run from its checkpoint when the run's own scoring did not finish.

    python scripts/score_checkpoint.py runs/<name>

Count control on Qwen3-8B, 8 Dec: a machine reached its deadline after training and before ``final.json``; the
checkpoint was on the laptop. Writes ``score.json`` in the run's folder with the scoring the tables read, computed
by the functions ``lsae.run`` uses for ``final.json``:

- ``eval_matched``: the test rows at exactly K, the common scale solved on the first validation rows;
- ``validation_at_k``: the probe's final validation rows at that scale (what choices are made on);
- ``validation``: one entry, the first validation rows with the gate as trained (the run's own count).

The run's unmatched test scoring and the scoring of its averaged thresholds are left out.
"""

import argparse
import json
import time
from pathlib import Path

from lsae.evaluation.mask import evaluate_mask
from lsae.run import _evaluate_matched, _validation_at_k, load_run
from lsae.training.runlog import environment


def score(run_dir: Path, model=None) -> dict:
    started = time.time()
    cfg, store, model, trainable = load_run(run_dir, model)
    if cfg.trainable.kind != "neuron_mask" or cfg.eval.matched is None:
        raise ValueError("score_checkpoint scores a neuron mask with a matched evaluation")
    rows = store.rows(getattr(cfg.data, cfg.eval.matched.split))[:cfg.eval.matched.contexts]
    own = evaluate_mask(model, trainable, rows, cfg.eval.batch_contexts, cfg.data.drop_first_position, cfg.run.device)
    matched = _evaluate_matched(cfg, model, trainable, store)
    out = {"run": cfg.run.name, "from": "checkpoint.pt, scored by scripts/score_checkpoint.py",
           "eval_split": cfg.eval.split, "eval_matched": matched,
           "validation": [{"split": cfg.eval.matched.split, "contexts": cfg.eval.matched.contexts, "gate_scale": 1.0,
                           **{key: own[key] for key in ("tokens", "kl", "ce_delta", "active")}}],
           "seconds": None, "environment": environment(cfg.run.device)}
    if cfg.log.probe is not None and cfg.log.probe.final_rows is not None:
        out["validation_at_k"] = _validation_at_k(cfg, model, trainable, store, matched)
    out["seconds"] = time.time() - started
    return out


def score_as_trained(run_dir: Path, model=None, write=None) -> dict:
    """The short scoring, for when there is no time to solve the scale: the test rows with the thresholds as trained
    (``eval``, the field of that name in ``final.json``), written at once, then the first validation rows the same
    way. No scale is solved, so the count is the run's own and is reported beside the KL."""
    from lsae.run import _evaluate

    started = time.time()
    cfg, store, model, trainable = load_run(run_dir, model)
    out = {"run": cfg.run.name, "from": "checkpoint.pt, scored by scripts/score_checkpoint.py --as-trained (no scale solved)",
           "eval_split": cfg.eval.split, "eval": _evaluate(cfg, model, trainable, store), "environment": environment(cfg.run.device)}
    out["seconds"] = time.time() - started
    if write is not None:
        write(out)
    rows = store.rows(getattr(cfg.data, cfg.eval.matched.split))[:cfg.eval.matched.contexts]
    own = evaluate_mask(model, trainable, rows, cfg.eval.batch_contexts, cfg.data.drop_first_position, cfg.run.device)
    out["validation"] = [{"split": cfg.eval.matched.split, "contexts": cfg.eval.matched.contexts, "gate_scale": 1.0,
                          **{key: own[key] for key in ("tokens", "kl", "ce_delta", "active")}}]
    out["seconds"] = time.time() - started
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--as-trained", action="store_true", help="the short scoring: no scale solved, the test rows first")
    args = parser.parse_args()

    def write(out: dict) -> None:
        (args.run_dir / "score.json").write_text(json.dumps(out) + "\n")

    if args.as_trained:
        out = score_as_trained(args.run_dir, write=write)
        write(out)
        print(json.dumps({"run": out["run"], "test_kl_as_trained": out["eval"]["kl"], "active": out["eval"]["active"], "seconds": round(out["seconds"])}))
        return
    out = score(args.run_dir)
    write(out)
    print(json.dumps({"run": out["run"], "test_kl_at_k": out["eval_matched"]["kl"], "gate_scale": out["eval_matched"]["gate_scale"],
                      "seconds": round(out["seconds"])}))


if __name__ == "__main__":
    main()
