"""Stage C's design check, the lead author's added read of 24 Nov: for each saved task-trained mask of
``runs/stC-design-gpt2``, and for uniform top-k at the same budget, the distinct neurons used on at least half of the
test prompts (and on at least one, again). Writes ``runs/stC-design-gpt2/by_prompt.json``."""
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import mib_pilot as pilot  # noqa: E402

from lsae.experiments import downstream as ds  # noqa: E402
from lsae.experiments import neurons  # noqa: E402
from lsae.run import load_model  # noqa: E402

from datasets import load_dataset  # noqa: E402

out_dir, device = Path("runs/stC-design-gpt2"), "cuda"
model = load_model("gpt2", device)
data = load_dataset("mib-bench/ioi")
splits = {s: ds.ioi_pairs(model, list(data[s]), device)[0] for s in ("train", "validation", "test")}
calibration = [p.clean for p in ds.chunks(splits["train"], pilot.BATCH)][:pilot.CALIBRATION_BATCHES]
layers, rows = model.cfg.n_layers, []
for share in neurons.SHARES:
    k = neurons.budget(neurons.GPT2, share)
    trained = pilot.fresh(model, {"kind": "threshold", "bandwidth": 0.2, "initial_active": float(k)}, calibration, device)
    trained.load_state_dict(torch.load(out_dir / f"B-K{k}-s42.pt", map_location=device, weights_only=True))
    topk = pilot.fresh(model, {"kind": "topk_layer", "k": [k // layers] * layers}, calibration, device)
    for arm, mask in (("task-trained", trained), ("topk-uniform", topk)):
        mask.gate_scale = ds.solve_share(model, mask, splits["validation"], target=float(k))
        row = {"arm": arm, "k": k, "share": share, "prompts": sum(len(p.right) for p in splits["test"]),
               "distinct_any": ds.distinct_neurons(model, mask, splits["test"]),
               "distinct_half": ds.neurons_by_prompt_share(model, mask, splits["test"], 0.5),
               "distinct_all": ds.neurons_by_prompt_share(model, mask, splits["test"], 1.0)}
        mask.gate_scale = 1.0
        rows.append(row)
        print(row, flush=True)
(out_dir / "by_prompt.json").write_text(json.dumps(rows, indent=1) + "\n")
