"""Score cross-layer BatchTopK runs under each inference gate: ``python scripts/score_clt.py 's5-CL-BatchTopK-*'``.

Writes ``scores.json`` into each run's directory: the evaluation of its config (test rows, loss with every MLP
replaced) four times, with the transcoder gated by its training selection, by the paper's per-latent thresholds, by
quantile-matched per-latent thresholds and by one calibrated threshold on the score. The last two are set on the
first 200 validation contexts (``lsae.evaluation.clt.calibrate_gates``). Needs the run's checkpoint.
"""

import argparse
import json
from pathlib import Path

import yaml

from lsae.data.activations import MultiSiteSource
from lsae.evaluation.clt import calibrate_gates, evaluate_clt
from lsae.experiments.crosslayer import CALIBRATION_CONTEXTS
from lsae.run import load_model, load_run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("patterns", nargs="+")
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    args = parser.parse_args()
    models = {}
    for run_dir in sorted({path for pattern in args.patterns for path in args.runs.glob(pattern)}):
        if not (run_dir / "checkpoint.pt").exists() or not (run_dir / "final.json").exists():
            print(f"{run_dir.name}: no finished run with a checkpoint; left out", flush=True)
            continue
        raw = yaml.safe_load((run_dir / "config.yaml").read_text())
        key = (raw["model"]["name"], raw["run"]["device"])
        if key not in models:
            models[key] = load_model(*key)
        cfg, store, model, transcoder = load_run(run_dir, models[key])
        if cfg.trainable.activation.kind != "cross_layer_batchtopk":
            print(f"{run_dir.name}: not a cross-layer BatchTopK run; left out", flush=True)
            continue
        held_out = store.rows(cfg.data.val)[:CALIBRATION_CONTEXTS]
        # read one batch at a time: the source is never turned into a list (200 contexts of every layer are about 15 GB)
        gates = calibrate_gates(transcoder, MultiSiteSource(model, held_out, cfg.eval.batch_contexts, cfg.data.drop_first_position, cfg.run.device))
        rows = store.rows(getattr(cfg.data, cfg.eval.split))[:cfg.eval.contexts]
        out = {"run": cfg.run.name, "calibrated_on": {"split": "val", "contexts": CALIBRATION_CONTEXTS, "tokens": gates["tokens"]},
               "global_threshold": gates["global"], "scores": {}}
        for name, gate in (("training", "batch"), ("published", "per_latent"), ("quantile", gates["quantile"]), ("global", gates["global"])):
            transcoder.inference_gate = gate
            out["scores"][name] = evaluate_clt(model, transcoder, rows, cfg.eval.batch_contexts, cfg.data.drop_first_position,
                                               cfg.run.device, spliced_loss=True)
            line = out["scores"][name]
            print(f"{run_dir.name} {name}: L0 {line['l0']:.1f} FVU {line['fvu']:.4f} loss increase {line['ce_delta']:.4f}", flush=True)
        (run_dir / "scores.json").write_text(json.dumps(out, indent=2) + "\n")
        print(f"{run_dir.name}: scored", flush=True)


if __name__ == "__main__":
    main()
