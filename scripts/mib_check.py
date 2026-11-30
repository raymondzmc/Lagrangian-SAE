"""A check of our handling of MIB's data and metric against MIB's own loader (hannamw/MIB-circuit-track):

    git clone https://github.com/hannamw/MIB-circuit-track /tmp/mib
    python scripts/mib_check.py --mib /tmp/mib --model Qwen/Qwen2.5-0.5B --ours runs/circuits-qwen2.5-0.5b

For each task, MIB's ``HFEAPDataset`` (its filters, its counterfactual, its answer tokens) gives the examples; the
unmodified model's mean logit difference on them is computed as MIB's ``logit_diff`` does (the last real token, the
clean answer less the counterfactual's), and set beside the ``m_full`` and the example count our scoring recorded.
It also counts the examples on which our loader and MIB's disagree on a prompt or an answer token. It does not run
MIB's circuit evaluation, whose units (edges, attention heads) differ from ours.
"""

import argparse
import importlib.util
import json
from pathlib import Path

import torch

from lsae.data.fused import forward
from lsae.experiments import circuits as C
from lsae.run import load_model

URLS = {"ioi": "mib-bench/ioi", "mcqa": "mib-bench/copycolors_mcqa"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mib", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--ours", type=Path, required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location("mib_dataset", args.mib / "MIB_circuit_track" / "dataset.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = load_model(args.model, args.device)
    out = {}
    for task, url in URLS.items():
        theirs = module.HFEAPDataset(url, model.tokenizer, split=args.split, task=task, model_name=args.model)
        rows = [theirs[i] for i in range(len(theirs))]                                  # (clean, counterfactual, [correct, incorrect])
        ours = C.load_examples(task, args.split, model.tokenizer)
        differ = sum(a != (b[0], b[1], b[2][0], b[2][1]) for a, b in zip(ours, rows)) + abs(len(ours) - len(rows))
        total, n = 0.0, 0
        with torch.no_grad():
            for start in range(0, len(rows), 10):
                part = rows[start:start + 10]
                tokens = model.to_tokens([r[0] for r in part], prepend_bos=True, padding_side="right").to(args.device)
                lengths = torch.tensor([model.to_tokens(r[0], prepend_bos=True).shape[1] for r in part], device=args.device)
                logits = forward(model, tokens).logits
                final = logits[torch.arange(len(part), device=args.device), lengths - 1]
                labels = torch.tensor([r[2] for r in part], device=args.device)
                picked = final.gather(-1, labels)
                total += float((picked[:, 0] - picked[:, 1]).double().sum())
                n += len(part)
        recorded = json.loads((args.ours / f"{task}-{args.split}.json").read_text())
        curve = next(iter(recorded["rankings"].values()))["by_signed_score"]
        out[task] = {"mib_examples": n, "our_examples": recorded["score_examples"], "examples_that_differ": differ,
                     "mib_mean_logit_difference": total / n, "our_m_full": curve["m_full"]}
        print(task, json.dumps(out[task]), flush=True)
    (args.ours / f"mib-check-{args.split}.json").write_text(json.dumps(out) + "\n")
    bad = [t for t, r in out.items() if r["examples_that_differ"] or r["mib_examples"] != r["our_examples"]
           or abs(r["mib_mean_logit_difference"] - r["our_m_full"]) > 1e-3 * max(1.0, abs(r["our_m_full"]))]
    if bad:
        raise SystemExit(f"disagrees with MIB's loader on: {' '.join(bad)}")
    print("agrees with MIB's loader on every task")


if __name__ == "__main__":
    main()
