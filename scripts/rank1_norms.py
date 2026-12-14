"""What the rank-1 term of M2 learned, read from a run's checkpoint where it is (published baselines):

    python scripts/rank1_norms.py runs/il17-topk-rcorr-rank1-*

Writes ``rank1-norms.json`` into each run that has a checkpoint and a final.json and no such file yet: the norms of
the output vectors q (mean, largest, by layer), the offset's, the per-neuron factor's mean size against its start,
and how far the re-mixing matrix and the bypass moved."""

import argparse
import json
from pathlib import Path

import torch


def norms(run: Path) -> dict:
    s = torch.load(run / "checkpoint.pt", map_location="cpu", weights_only=True)["trainable"]
    q, p, b = s["correction_rank1_out"].float(), s["correction_rank1_in"].float(), s["correction_bias"].float()
    eye = torch.eye(q.shape[-1])
    return {"q_norm_mean": float(q.norm(dim=-1).mean()), "q_norm_max": float(q.norm(dim=-1).max()),
            "q_norm_by_layer": q.norm(dim=-1).mean(-1).tolist(), "offset_norm_mean": float(b.norm(dim=-1).mean()),
            "p_abs_mean": float(p.abs().mean()), "p_abs_mean_at_start": 0.5 / p.shape[-1] ** 0.5,
            "recon_change_norm_mean": float(torch.stack([(m.float() - eye).norm() for m in s["correction_recon"]]).mean()),
            "skip_norm_mean": float(torch.stack([m.float().norm() for m in s["correction_weight"]]).mean())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args()
    for run in args.runs:
        out = run / "rank1-norms.json"
        if out.exists() or not (run / "checkpoint.pt").exists() or not (run / "final.json").exists():
            continue
        out.write_text(json.dumps(norms(run)) + "\n")
        print(f"{run.name}: written", flush=True)


if __name__ == "__main__":
    main()
