"""The paper's figures, generated from ``runs/``: ``python scripts/figures.py`` (needs the ``paper`` extra).

- ``fig1-kl-vs-share``: KL to the unmodified model against the share of MLP neurons active, at a matched count, one
  panel per model; the learned mask, uniform top-k, one threshold per layer, greedy cross-layer allocation, and uniform
  top-k with a trained correction (which changes the model, dashed).
- ``fig3-ablations``: the learned mask's lead over each ablation on GPT-2 small at 5% and 10% active.
- ``fig5-faithfulness``: gate 4's pilot, faithfulness on MIB's IOI test split against the share of neurons kept.

Every point is a mean over the seeds run (three, except the correction on Qwen2.5-1.5B: one); the spread across seeds
is in the reports' tables and is smaller than the markers. Figures go to ``paper/figures/`` as PDF and PNG.
"""

import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from lsae.experiments import neuron_ablations, neurons  # noqa: E402

OUT = Path("paper/figures")
# the reference categorical palette, fixed order (validated: scripts of the dataviz skill, light surface)
SERIES = {
    neurons.LEARNED: ("Learned thresholds", "#2a78d6", "o", "-"),
    "topk-uniform": ("Uniform top-k", "#eb6834", "s", "-"),
    "L-pct": ("Threshold per layer (CATS)", "#1baf7a", "^", "-"),
    "topk-greedy": ("Greedy allocation", "#eda100", "D", "-"),
    "topk-uniform+rcorr": ("Top-k + trained correction", "#e87ba4", "v", "--"),
}
INK, MUTED, GRID = "#1f1f1e", "#6b6a63", "#e6e5e0"


SHARE_TICKS = (0.02, 0.05, 0.1, 0.3, 0.5)


def share_axis(ax) -> None:
    ax.set_xscale("log")
    ax.set_xticks(SHARE_TICKS, [f"{t:.0%}" for t in SHARE_TICKS])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlim(0.016, 0.62)


def style(ax) -> None:
    ax.grid(True, color=GRID, linewidth=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)


def finals() -> list[dict]:
    by = neurons.finals_by_name("runs")
    return [f for name, f in by.items() if name.split("-")[0] in ("ng", "nq", "nq15", "ngl", "nql", "nq15l")]


def mean_kl_any_seeds(fs: list[dict], setting, arm: str, k: int) -> float | None:
    cell = neurons._cell(fs, setting, arm, k)
    return statistics.fmean(e["kl"] for e in cell.values()) if cell else None


def fig1(fs: list[dict]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
    for ax, (setting, title) in zip(axes, ((neurons.GPT2, "GPT-2 small"), (neurons.QWEN, "Qwen2.5-0.5B"),
                                          (neurons.QWEN15, "Qwen2.5-1.5B"))):
        total = setting.n_layers * setting.n_neurons
        for arm, (label, color, marker, line) in SERIES.items():
            points = [(k / total, mean_kl_any_seeds(fs, setting, arm, k)) for k in neurons.budgets(setting)]
            points = [(s, v) for s, v in points if v is not None]
            if not points:
                continue
            xs, ys = zip(*points)
            ax.plot(xs, ys, line, color=color, linewidth=2, marker=marker, markersize=5, label=label,
                    markeredgecolor="white", markeredgewidth=0.8)
        share_axis(ax)
        ax.set_yscale("log")
        ax.set_title(title, fontsize=10, color=INK)
        ax.set_xlabel("Share of MLP neurons active", fontsize=9, color=INK)
        style(ax)
    axes[0].set_ylabel("KL to the unmodified model (nats)", fontsize=9, color=INK)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 1.05))
    fig.tight_layout()
    save(fig, "fig1-kl-vs-share")


def fig3(fs: list[dict]) -> None:
    names = {"M-layer": "One threshold per layer", "HC-static": "Static gate per neuron",
             "M-dual-zero": "Dropped neurons at zero", "M-dual-perlayer": "One multiplier per layer"}
    fig, ax = plt.subplots(figsize=(5.5, 2.6))
    rows = list(names)
    for offset, (k, color) in zip((-0.18, 0.18), ((neuron_ablations.KS[0], "#2a78d6"), (neuron_ablations.KS[1], "#eb6834"))):
        values = []
        for ablation in rows:
            lead = neurons.lead(fs, neurons.LEARNED, ablation, neurons.GPT2, k)
            values.append(0.0 if lead is None else 100 * lead["mean"])
        ax.barh([i + offset for i in range(len(rows))], values, height=0.34, color=color,
                label=f"{k / (12 * 3072):.0%} active", edgecolor="white", linewidth=1)
        for i, v in enumerate(values):
            ax.text(v + 1.5, i + offset, f"{v:.0f}%", va="center", fontsize=7, color=INK)
    ax.axvline(100 * neuron_ablations.WITHIN, color=MUTED, linewidth=1, linestyle=":")
    ax.text(100 * neuron_ablations.WITHIN + 1, -0.62, "under 15% would stop the direction (first two rows)", fontsize=6.5, color=MUTED)
    ax.set_yticks(range(len(rows)), [names[r] for r in rows], fontsize=8, color=INK)
    ax.set_ylim(len(rows) - 0.5, -0.8)
    ax.set_xlabel("Learned mask's KL reduction over the ablation (GPT-2 small)", fontsize=8, color=INK)
    ax.set_xlim(0, 110)
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    style(ax)
    fig.tight_layout()
    save(fig, "fig3-ablations")


def fig5() -> None:
    path = Path("runs/g4-pilot-gpt2/final.json")
    if not path.exists():
        return
    f = json.loads(path.read_text())
    arms = {"B": ("Thresholds trained on the task", "#2a78d6", "o"),
            "A": ("Task-agnostic learned thresholds", "#1baf7a", "^"),
            "topk-uniform": ("Uniform top-k", "#eb6834", "s"),
            "attribution": ("Attribution top-k", "#eda100", "D")}
    fig, ax = plt.subplots(figsize=(4.8, 3.0))
    for arm, (label, color, marker) in arms.items():
        cells: dict = {}
        for r in f["arms"].get(arm, []):
            cells.setdefault(r["k"], []).append(r)
        points = sorted((statistics.fmean(r["share"] for r in rows), statistics.fmean(r["faithfulness"] for r in rows))
                        for rows in cells.values())
        xs, ys = zip(*points)
        ax.plot(xs, ys, "-", color=color, linewidth=2, marker=marker, markersize=5, label=label,
                markeredgecolor="white", markeredgewidth=0.8)
    share_axis(ax)
    ax.set_xlabel("Share of MLP neurons kept", fontsize=9, color=INK)
    ax.set_ylabel("Faithfulness on IOI (MIB's metric)", fontsize=9, color=INK)
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    style(ax)
    fig.tight_layout()
    save(fig, "fig5-faithfulness")


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{suffix}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT / name}.pdf and .png")


def main() -> None:
    fs = finals()
    fig1(fs)
    fig3(fs)
    fig5()


if __name__ == "__main__":
    main()
