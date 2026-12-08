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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    out = score(args.run_dir)
    (args.run_dir / "score.json").write_text(json.dumps(out) + "\n")
    print(json.dumps({"run": out["run"], "test_kl_at_k": out["eval_matched"]["kl"], "gate_scale": out["eval_matched"]["gate_scale"],
                      "seconds": round(out["seconds"])}))


if __name__ == "__main__":
    main()
