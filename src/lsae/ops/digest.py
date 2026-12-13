"""A run's digest, the query tool's tables, the glossary and the index (plans/archive/2026-11-27-improvement-loop.md).

``build`` turns ``runs/<id>/{config.yaml, final.json, metrics.parquet, hypothesis.md}`` into the text of
``digest.md``: the same sections in the same order for every run, at most 150 lines, validation numbers only (the
test KL is not in it: a postmortem's first six sections are written before that number is looked at). Every event of
the timeline comes from a fixed rule here. ``check`` recomputes three of the digest's numbers from the raw file by
another route and raises if the text does not carry them.

``hypothesis.md`` starts with a block between ``---`` lines: ``parent``, ``change`` (one sentence), ``baseline``
(the tuned baseline's run), ``mask_alone``, ``previous_best``; a run id or ``none``.
"""

import json
import math
from pathlib import Path

import pandas as pd
import yaml

from lsae.training.probe import SCHEMA

MAX_LINES = 150
LINEAGE = ("parent", "change", "baseline", "mask_alone", "previous_best")
TRAJECTORY = ("validation_kl", "train_kl_window_mean", "active_count", "multiplier", "selection_movement_from_start",
              "kept_overlap_with_topk", "correction_recon_change_from_start", "output_share_from_bypass")
PER_LAYER = ("active_count", "output_share_from_kept_neurons", "output_share_from_bypass", "output_share_from_offset",
             "single_layer_kl", "selection_movement_from_start", "correction_recon_change_from_start", "correction_skip_norm")
SETTLED = 0.01          # "within 1%" of a final value
FLIP_RATE = 0.001       # kept-set change per 100 steps under which the kept set has stopped moving
CORRECTION_STILL = 1e-4  # update-to-weight ratio under which the correction has stopped changing
SPIKE_DEVIATIONS, SPIKE_RATIO = 6.0, 2.0
STILL_IMPROVING = -0.01  # validation KL falling by more than 1% of itself over the last 10% of steps


def sig(x, digits: int = 3) -> str:
    """Three significant figures, plain notation where it stays short."""
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "-"
    x = float(x)
    if x == 0:
        return "0"
    exponent = math.floor(math.log10(abs(x)))
    if digits <= exponent < 6:       # a count: whole, rounded to the figures asked for
        return f"{round(x, digits - 1 - exponent):.0f}"
    if exponent >= 6 or exponent < -4:
        return f"{x:.{digits - 1}e}"
    rounded = round(x, digits - 1 - exponent)
    return f"{rounded:.{max(0, digits - 1 - exponent)}f}"


def whole(x) -> str:
    """A count of neurons: to the neuron from 1,000 up, one decimal below."""
    if x is None:
        return "-"
    return f"{x:.0f}" if abs(x) >= 1000 else f"{x:.1f}"


def percent(new, old) -> str:
    if new is None or old is None or old == 0:
        return "-"
    return f"{100 * (new - old) / old:+.1f}%"


# ----------------------------------------------------------------------------------- reading a run


def read_hypothesis(path: Path) -> tuple[dict, str]:
    """The lineage block and the text after it; an absent file gives an empty lineage."""
    meta = dict.fromkeys(LINEAGE)
    if not path.exists():
        return meta, ""
    text = path.read_text()
    if text.startswith("---"):
        _, block, text = text.split("---", 2)
        # one "key: value" a line, read by hand: a change's sentence may hold colons of its own
        loaded = {key.strip(): value.strip() for key, _, value in (line.partition(":") for line in block.splitlines() if line.strip())}
        unknown = set(loaded) - set(LINEAGE)
        if unknown:
            raise ValueError(f"{path}: unknown lineage keys {sorted(unknown)}")
        meta.update({k: (None if str(v).lower() == "none" else v) for k, v in loaded.items()})
    return meta, text.strip()


class Run:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.id = self.path.name
        self.config = yaml.safe_load((self.path / "config.yaml").read_text())
        final = self.path / "final.json"
        self.final = json.loads(final.read_text()) if final.exists() else {}
        raw = self.path / "metrics.parquet"
        self.table = pd.read_parquet(raw) if raw.exists() else pd.DataFrame(columns=["step", "metric", "layer", "value"])
        self.lineage, self.hypothesis = read_hypothesis(self.path / "hypothesis.md")

    def series(self, metric: str, layer: int = -1) -> pd.Series:
        t = self.table
        rows = t[(t.metric == metric) & (t.layer == layer)].sort_values("step")
        return pd.Series(rows.value.to_numpy(), index=rows.step.to_numpy())

    def last(self, metric: str, layer: int = -1):
        s = self.series(metric, layer)
        return None if s.empty else float(s.iloc[-1])

    def by_layer(self, metric: str) -> dict[int, float]:
        t = self.table
        rows = t[(t.metric == metric) & (t.layer >= 0)]
        if rows.empty:
            return {}
        rows = rows[rows.step == rows.step.max()]
        return {int(layer): float(v) for layer, v in zip(rows.layer, rows.value)}

    @property
    def steps(self) -> int:
        return int(self.final.get("steps", self.table.step.max() if len(self.table) else 0))

    @property
    def k(self) -> float:
        matched = (self.config.get("eval") or {}).get("matched")
        return float(matched["target_l0"]) if matched else float("nan")

    def validation_at_k(self) -> tuple[float | None, str]:
        """The run's validation KL at exactly K and where it comes from (older runs have other validation numbers)."""
        f = self.final
        if "validation_at_k" in f:
            return float(f["validation_at_k"]["kl"]), "at exactly K, 592 contexts"
        if "validation_matched" in f:
            return float(f["validation_matched"]["kl"]), "at exactly K, earlier scoring"
        if f.get("validation"):
            return float(f["validation"][-1]["kl"]), "at its own count, 400 contexts"
        return None, "not scored"


def flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for key, value in d.items():
        if isinstance(value, dict):
            out.update(flatten(value, f"{prefix}{key}."))
        else:
            out[f"{prefix}{key}"] = value
    return out


def config_diff(run: Run, parent: Run | None, limit: int = 8) -> list[str]:
    if parent is None:
        return ["(no parent)"]
    mine, theirs = flatten(run.config), flatten(parent.config)
    skip = ("run.name", "run.arm", "run.test", "log.probe", "log.snapshot_at")
    def short(value) -> str:
        text = str(value)
        return text if len(text) <= 60 else text[:57] + "..."

    lines = [f"{key}: {short(theirs.get(key, '(absent)'))} -> {short(mine.get(key, '(absent)'))}"
             for key in sorted(set(mine) | set(theirs))
             if mine.get(key) != theirs.get(key) and not key.startswith(skip)]
    if len(lines) > limit:
        lines = lines[:limit - 1] + [f"... and {len(lines) - limit + 1} more keys"]
    return lines or ["(identical apart from names and logging)"]


# ----------------------------------------------------------------------------------- the fixed rules


def last_10_percent(s: pd.Series, steps: int) -> pd.Series:
    return s[s.index >= steps - max(1, steps // 10)]


def slope_over_tail(s: pd.Series, steps: int) -> float | None:
    """The fitted change of a series over the last 10% of steps, as a share of its mean there."""
    tail = last_10_percent(s, steps)
    if len(tail) < 3 or tail.mean() == 0:
        return None
    x = tail.index.to_numpy(dtype=float)
    y = tail.to_numpy(dtype=float)
    slope = ((x - x.mean()) * (y - y.mean())).sum() / ((x - x.mean()) ** 2).sum()
    return float(slope * (x.max() - x.min()) / y.mean())


def settles(s: pd.Series, inside) -> int | None:
    """The first logged step from which ``inside(value)`` holds at every later logged step; None if it never does."""
    ok = [bool(inside(v)) for v in s.to_numpy()]
    if not ok or not ok[-1]:
        return None
    index = len(ok) - 1
    while index > 0 and ok[index - 1]:
        index -= 1
    return int(s.index[index])


def reaches(s: pd.Series, share: float = 0.9) -> int | None:
    """The first logged step at which a quantity that starts at zero is at ``share`` of its final value."""
    if s.empty or s.iloc[-1] <= 0:
        return None
    hit = s[s >= share * s.iloc[-1]]
    return None if hit.empty else int(hit.index[0])


def spikes(run: Run) -> list[tuple[int, float, float]]:
    """Light points whose largest training KL is above the previous window's mean by six of its standard deviations
    and above twice that mean: (step, the maximum, the previous mean). (Until round 1 the rule was three standard
    deviations alone, which a third of the windows of every healthy run met: a window is 10 to 50 batches.)"""
    mean, top, sd = (run.series(f"train_kl_window_{name}") for name in ("mean", "max", "standard_deviation"))
    out = []
    for before, step in zip(top.index[:-1], top.index[1:]):
        if (before in mean.index and before in sd.index and sd[before] > 0
                and top[step] > mean[before] + SPIKE_DEVIATIONS * sd[before] and top[step] > SPIKE_RATIO * mean[before]):
            out.append((int(step), float(top[step]), float(mean[before])))
    return out


def flip_rate(run: Run) -> pd.Series:
    """Kept-set change per 100 steps at each light point."""
    change = run.series("kept_change_from_previous_log")
    if change.empty:
        return change
    steps = change.index.to_numpy(dtype=float)
    gaps = steps - pd.Series(steps).shift(1, fill_value=0).to_numpy()
    return pd.Series(change.to_numpy() / gaps.clip(min=1) * 100, index=change.index)


def timeline(run: Run) -> list[tuple[int, str]]:
    events = []
    val = run.series("validation_kl")
    if not val.empty:
        events.append((int(val.idxmin()), f"best validation_kl on the probe batch: {sig(val.min())} nats"))
    count = run.series("active_count")
    if not count.empty and run.k == run.k:
        step = settles(count, lambda v: abs(v - run.k) <= SETTLED * run.k)
        events.append((step if step is not None else run.steps,
                       "active_count within 1% of K from here on" if step is not None else "active_count never settles within 1% of K"))
    multiplier = run.series("multiplier")
    if not multiplier.empty and multiplier.iloc[-1] != 0:
        end = multiplier.iloc[-1]
        step = settles(multiplier, lambda v: abs(v - end) <= SETTLED * abs(end))
        events.append((step, f"multiplier within 1% of its final value ({sig(end)}) from here on"))
    rate = flip_rate(run)
    if not rate.empty:
        step = settles(rate, lambda v: v < FLIP_RATE)
        events.append((step if step is not None else run.steps,
                       "kept set changes by under 0.001 per 100 steps from here on" if step is not None
                       else f"kept set never stops changing (final rate {sig(rate.iloc[-1])} per 100 steps)"))
    ratio = run.series("correction_update_to_weight_ratio")
    if not ratio.empty:
        step = settles(ratio, lambda v: v < CORRECTION_STILL)
        events.append((step if step is not None else run.steps,
                       "correction_update_to_weight_ratio under 1e-4 from here on" if step is not None
                       else f"correction never stops changing (final ratio {sig(ratio.iloc[-1])})"))
    for metric, label in (("selection_movement_from_start", "selection numbers at 90% of their final movement"),
                          ("correction_recon_change_from_start", "re-mixing matrix at 90% of its final change"),
                          ("correction_skip_norm", "bypass matrix at 90% of its final norm"),
                          ("output_share_from_bypass", "output_share_from_bypass at 90% of its final value")):
        step = reaches(run.series(metric))
        if step is not None:
            events.append((step, label))
    found = spikes(run)
    for step, top, before in sorted(found, key=lambda e: -e[1] / e[2])[:3]:
        events.append((step, f"spike: one training batch at {sig(top)} nats against a mean of {sig(before)} before it"))
    return sorted(events, key=lambda e: e[0])


def health(run: Run) -> list[str]:
    lines = []
    count, k = run.last("active_count"), run.k
    if count is None:
        lines.append("- reached the count: not measured")
    else:
        lines.append(f"- reached the count: {'yes' if abs(count - k) <= SETTLED * k else 'no'} "
                     f"(active_count {whole(count)} against K {whole(k)}, {percent(count, k)})")
    bad = int((~run.table.value.apply(math.isfinite)).sum()) if len(run.table) else 0
    found = spikes(run)
    lines.append(f"- NaN or spike: {'yes' if bad or found else 'no'} ({bad} non-finite values, {len(found)} of "
                 f"{max(0, len(run.series('train_kl_window_max')) - 1)} windows with a spike)")
    slope = slope_over_tail(run.series("validation_kl"), run.steps)
    if slope is None:
        lines.append("- still improving at the end: not measured")
    else:
        lines.append(f"- still improving at the end: {'yes' if slope < STILL_IMPROVING else 'no'} "
                     f"(validation_kl changes by {100 * slope:+.2f}% of itself over the last 10% of steps)")
    train = last_10_percent(run.series("train_kl_window_mean"), run.steps)
    val = last_10_percent(run.series("validation_kl"), run.steps)
    if train.empty or val.empty:
        lines.append("- train-validation gap: not measured")
    else:
        lines.append(f"- train-validation gap: validation_kl {sig(val.mean())} against train_kl_window_mean {sig(train.mean())} "
                     f"over the last 10% of steps ({percent(val.mean(), train.mean())})")
    return lines


def anomalies(run: Run) -> list[str]:
    out = []
    counts = run.by_layer("active_count")
    if counts:
        uniform = run.k / len(counts)
        low = [layer for layer, v in counts.items() if v < 0.1 * uniform]
        high = [layer for layer, v in counts.items() if v > 3 * uniform]
        if low:
            out.append(f"layers keeping under a tenth of the uniform count ({sig(uniform)}): {low}")
        if high:
            out.append(f"layers keeping over three times the uniform count ({sig(uniform)}): {high}")
    single = run.by_layer("single_layer_kl")
    if single:
        median = sorted(single.values())[len(single) // 2]
        worst = max(single, key=single.get)
        if median > 0 and single[worst] > 5 * median:
            out.append(f"layer {worst} alone costs {sig(single[worst])} nats, {sig(single[worst] / median)} times the median layer")
    scale = run.last("gate_scale_for_exactly_k")
    if scale is not None and abs(scale - 1) > 0.05:
        out.append(f"the mask needs a scale of {sig(scale)} on its selection numbers to keep exactly K")
    share = run.last("selection_gradient_share_nonzero")
    if share is not None and share < 0.05:
        out.append(f"only {sig(share)} of selection numbers get a gradient at the end")
    agreement = run.series("selection_gradient_half_batch_sign_agreement")
    if not agreement.empty and agreement.iloc[-1] < 0.55:
        out.append(f"selection gradient is near noise at the end: half-batch sign agreement {sig(agreement.iloc[-1])}")
    val = run.series("validation_kl")
    if not val.empty and val.iloc[-1] > 1.05 * val.min():
        out.append(f"validation_kl ends {percent(val.iloc[-1], val.min())} above its best (step {int(val.idxmin())})")
    seconds, total = run.last("probe_seconds"), run.final.get("train_seconds")
    if seconds is not None and total and seconds > 0.1 * total:
        out.append(f"the probe took {sig(seconds)} of {sig(total)} seconds, over the 10% allowed")
    bypass = run.by_layer("output_share_from_bypass")
    heavy = [layer for layer, v in bypass.items() if v > 0.5]
    if heavy:
        out.append(f"layers whose output is more than half bypass: {heavy}")
    return out


# ----------------------------------------------------------------------------------- the text


def log_spaced(steps: list[int], n: int = 12) -> list[int]:
    """About ``n`` of ``steps``, evenly spaced on a log axis, first and last included."""
    steps = sorted(set(steps))
    if len(steps) <= n:
        return steps
    positive = [s for s in steps if s > 0]
    wanted = [positive[0] * (positive[-1] / positive[0]) ** (i / (n - 2)) for i in range(n - 1)]
    return sorted({steps[0], steps[-1]} | {min(positive, key=lambda s: abs(math.log(s) - math.log(w))) for w in wanted})


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(r) + " |" for r in rows]


def unit(metric: str) -> str:
    definition, unit_, _, better = SCHEMA[metric]
    return f"{metric} ({unit_}; {better} is better)" if better in ("lower", "higher") else f"{metric} ({unit_})"


def key_numbers(run: Run, others: dict[str, Run | None]) -> list[str]:
    columns = [("this run", run)] + [(name.replace("_", " "), other) for name, other in others.items()]
    rows = []
    mine, source = run.validation_at_k()
    line = ["validation KL at exactly K (nats; lower is better)"]
    for name, other in columns:
        if other is None:
            line.append("-")
            continue
        theirs, where = other.validation_at_k()
        line.append(sig(theirs) + ("" if where == source else f" ({where})") + ("" if other is run else f" [{percent(mine, theirs)}]"))
    rows.append(line)
    for label, metric, digits in (("probe validation_kl_at_exactly_k, final step (nats; lower is better)", "validation_kl_at_exactly_k", 3),
                                  ("probe validation_kl at own count, final step (nats; lower is better)", "validation_kl", 3),
                                  ("active_count, final step (neurons per token; nearer K is better)", "active_count", 4)):
        mine = run.last(metric)
        rows.append([label] + ["-" if o is None else (whole(o.last(metric)) if metric == "active_count" else sig(o.last(metric), digits)) + ("" if o is run or metric == "active_count" else f" [{percent(mine, o.last(metric))}]")
                               for _, o in columns])
    rows.append(["trained numbers (count)"] + ["-" if o is None else str(o.final.get("trained_parameters", "-")) for _, o in columns])
    rows.append(["training steps (count)"] + ["-" if o is None else str(o.steps) for _, o in columns])
    note = "Brackets: this run against that column, in percent (negative means this run is lower)."
    return _table(["quantity"] + [name for name, _ in columns], rows) + ["", note, f"This run's validation number: {source}."]


def build(run_dir: str | Path, runs_root: str | Path | None = None) -> str:
    run = Run(run_dir)
    root = Path(runs_root) if runs_root is not None else run.path.parent

    def other(key: str) -> Run | None:
        name = run.lineage.get(key)
        return Run(root / name) if name and (root / name / "config.yaml").exists() else None

    parent = other("parent")
    env = run.final.get("environment", {})
    mask = run.config["trainable"]["mask"]
    out = [f"# Digest: {run.id}", "", "## a. Header", ""]
    out += [f"- run: {run.id}",
            f"- parent: {run.lineage.get('parent') or 'none'}",
            f"- git commit: {str(env.get('git_commit', 'unknown'))[:10]}{' (modified tree)' if env.get('git_dirty') else ''}",
            f"- model: {run.config['model']['name']}; K = {run.k:.0f} neurons per token; seed {run.config['run']['seed']}; "
            f"{run.steps} steps; mask kind {mask['kind']}; correction {run.config['trainable'].get('correction') or 'none'}",
            f"- change from the parent: {run.lineage.get('change') or 'not stated'}",
            "- config diff from the parent:"] + [f"  - {line}" for line in config_diff(run, parent)]
    out += ["", "## b. Hypothesis and predictions", ""]
    body = [f"**{line.lstrip('# ')}**" if line.startswith("#") else line   # its headings are not the digest's sections
            for line in run.hypothesis.splitlines()] or ["(no hypothesis.md)"]
    out += body[:18] + (["(cut here; the rest is in hypothesis.md)"] if len(body) > 18 else [])
    out += ["", "## c. Health flags", ""] + health(run)
    out += ["", "## d. Key numbers", ""] + key_numbers(run, {key: other(key) for key in ("baseline", "mask_alone", "previous_best")})
    out += ["", "## e. Timeline (fixed rules; step = optimiser steps taken)", ""]
    out += [f"- step {step}: {text}" for step, text in timeline(run)] or ["- nothing logged"]
    out += ["", "## f. Trajectory", ""]
    have = [m for m in TRAJECTORY if not run.series(m).empty]
    steps = log_spaced(sorted(run.series("validation_kl").index), 12)
    out += _table(["step"] + have, [[str(s)] + [sig(run.series(m).get(s)) for m in have] for s in steps])
    out += ["", "Units: " + "; ".join(unit(m) for m in have) + "."]
    out += ["", "## g. Per layer (final values; layers numbered from 0)", ""]
    layered = [m for m in PER_LAYER if run.by_layer(m)]
    values = {m: run.by_layer(m) for m in layered}
    layers = sorted(set().union(*[set(v) for v in values.values()])) if values else []
    out += _table(["layer"] + layered, [[str(layer)] + [sig(values[m].get(layer)) for m in layered] for layer in layers])
    flagged = anomalies(run)
    out += ["", "## h. Anomalies", ""] + ([f"- {line}" for line in flagged[:8]] or ["- none flagged"])
    text = "\n".join(_fit(out)) + "\n"
    check(run_dir, text)
    return text


def _fit(lines: list[str]) -> list[str]:
    """At most ``MAX_LINES``: blank lines between a heading and its content go first."""
    if len(lines) <= MAX_LINES:
        return lines
    trimmed = [line for i, line in enumerate(lines) if not (line == "" and i > 0 and lines[i - 1].startswith("## "))]
    if len(trimmed) > MAX_LINES:
        raise ValueError(f"the digest has {len(trimmed)} lines; the limit is {MAX_LINES}")
    return trimmed


def check(run_dir: str | Path, text: str) -> None:
    """Three of the digest's numbers again, from the raw file by another route (pyarrow, no pandas series): the
    final probe validation KL, the step of the best one, and the final count. Raises if the text does not carry them."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    raw = Path(run_dir) / "metrics.parquet"
    if not raw.exists():
        return
    table = pq.read_table(raw)

    def rows(metric: str) -> list[tuple[int, float]]:
        mask = pc.and_(pc.equal(table["metric"], metric), pc.equal(table["layer"], -1))
        picked = table.filter(mask)
        return sorted(zip(picked["step"].to_pylist(), picked["value"].to_pylist()))

    val, count = rows("validation_kl"), rows("active_count")
    if not val or not count:
        return
    best_step = min(val, key=lambda r: (r[1], r[0]))[0]
    wanted = {
        "probe validation_kl at own count, final step": f"| {sig(val[-1][1])}",
        "best validation_kl on the probe batch": f"- step {best_step}: best validation_kl",
        "reached the count": f"active_count {whole(count[-1][1])} against",
    }
    for label, piece in wanted.items():
        lines = [ln for ln in text.splitlines() if label in ln]     # (a hypothesis copied into section b may use the same words)
        line = next((ln for ln in lines if piece in ln), lines[0] if lines else None)
        if line is None or piece not in line:
            raise AssertionError(f"digest check failed for {Path(run_dir).name}: expected {piece!r} on the line with "
                                 f"{label!r}, found {line!r}")


# ----------------------------------------------------------------------------------- the query tool


def query(run_dirs: list[str | Path], metric: str, layers: tuple[int, int] | None, steps: tuple[int, int] | None,
          max_rows: int = 40) -> str:
    """One metric as a table of at most ``max_rows`` rows: a column per layer (or per run for the whole model)."""
    if metric not in SCHEMA:
        near = [m for m in SCHEMA if metric.split("_")[0] in m]
        raise KeyError(f"{metric} is not a logged quantity; similar: {near[:8]}")
    columns = {}
    for run_dir in run_dirs:
        run = Run(run_dir)
        if layers is None:
            columns[run.id if len(run_dirs) > 1 else "whole model"] = run.series(metric)
        else:
            for layer in range(layers[0], layers[1] + 1):
                columns[(f"{run.id} " if len(run_dirs) > 1 else "") + f"layer {layer}"] = run.series(metric, layer)
    columns = {name: s for name, s in columns.items() if not s.empty}
    if not columns:
        return f"{metric}: nothing logged for this selection\n"
    if len(columns) > 12:
        raise ValueError(f"{len(columns)} columns; narrow --layers to at most 12")
    index = sorted(set().union(*[set(s.index) for s in columns.values()]))
    if steps is not None:
        index = [s for s in index if steps[0] <= s <= steps[1]]
    if len(index) > max_rows:
        index = [index[round(i * (len(index) - 1) / (max_rows - 1))] for i in range(max_rows)]
    lines = [unit(metric), SCHEMA[metric][0], ""]
    lines += _table(["step"] + list(columns), [[str(s)] + [sig(c.get(s)) for c in columns.values()] for s in index])
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------------------- glossary and index


def schema_text() -> str:
    lines = ["# Logged quantities", "",
             "One line per quantity in `runs/<id>/metrics.parquet` (written by `lsae.training.probe`, read through",
             "`scripts/digest.py` and `scripts/logq.py`). Layer -1 is the whole model; layers are numbered from 0. A step is",
             "the number of optimiser steps taken, so step 0 is the mask as prepared. Generated by `scripts/digest.py schema`.", ""]
    lines += _table(["name", "definition", "unit", "typical range", "better"],
                    [[f"`{name}`", definition, unit_, typical or "-", better] for name, (definition, unit_, typical, better) in SCHEMA.items()])
    return "\n".join(lines) + "\n"


INDEX_HEAD = ["# Run index", "",
              "One line per run of the improvement loop, appended after its postmortem (`scripts/digest.py index`).",
              "Validation KL is at exactly K on validation rows; the difference is against the tuned baseline named in the",
              "run's hypothesis.md (negative: this run is lower).", "",
              "| run | parent | change | validation KL at K (nats) | against tuned baseline | verdict | postmortem |",
              "|---|---|---|---|---|---|---|"]


def index_line(run_dir: str | Path, verdict: str) -> str:
    run = Run(run_dir)
    baseline = run.lineage.get("baseline")
    theirs = None
    if baseline and (run.path.parent / baseline / "final.json").exists():
        theirs = Run(run.path.parent / baseline).validation_at_k()[0]
    mine = run.validation_at_k()[0]
    link = f"[postmortem]({run.id}/postmortem.md)" if (run.path / "postmortem.md").exists() else "-"
    return (f"| {run.id} | {run.lineage.get('parent') or 'none'} | {run.lineage.get('change') or '-'} | {sig(mine)} | "
            f"{'is the baseline' if run.id == baseline or verdict == 'baseline' else percent(mine, theirs)} | {verdict} | {link} |")


def add_to_index(run_dir: str | Path, verdict: str, index: str | Path) -> str:
    index = Path(index)
    lines = index.read_text().splitlines() if index.exists() else list(INDEX_HEAD)
    line = index_line(run_dir, verdict)
    name = Path(run_dir).name
    lines = [existing for existing in lines if not existing.startswith(f"| {name} |")] + [line]
    index.write_text("\n".join(lines) + "\n")
    return line


REVIEW = (("selection_movement_from_start", "selection moved"), ("kept_overlap_with_topk", "overlap with top-k"),
          ("kept_share_inside_own_count_topk", "inside own-count top-k"), ("kept_overlap_with_reference_mask", "overlap with reference mask"),
          ("output_share_from_bypass", "bypass share"), ("output_share_from_kept_neurons", "kept-neuron share"),
          ("correction_recon_change_from_start", "re-mixing change"), ("selection_gradient_half_batch_sign_agreement", "half-batch sign agreement"),
          ("gate_scale_for_exactly_k", "scale for exactly K"))


def review(run_dirs: list[str | Path]) -> str:
    """The cross-run table: one row per run, validation numbers and the final value of the key diagnostics."""
    header = ["run", "validation KL at K", "against baseline", "falling at the end", "selection at 90% (step)",
              "re-mixing at 90% (step)"] + [label for _, label in REVIEW]
    rows = []
    for run_dir in run_dirs:
        run = Run(run_dir)
        mine = run.validation_at_k()[0]
        baseline = run.lineage.get("baseline")
        theirs = None
        if baseline and baseline != run.id and (run.path.parent / baseline / "final.json").exists():
            theirs = Run(run.path.parent / baseline).validation_at_k()[0]
        slope = slope_over_tail(run.series("validation_kl"), run.steps)
        rows.append([run.id, sig(mine), percent(mine, theirs), "-" if slope is None else f"{100 * slope:+.1f}%",
                     str(reaches(run.series("selection_movement_from_start")) or "-"),
                     str(reaches(run.series("correction_recon_change_from_start")) or "-")]
                    + [sig(run.last(metric)) for metric, _ in REVIEW])
    return "\n".join(_table(header, rows)) + "\n"


def plots(run_dir: str | Path) -> list[Path]:
    """The standard plots as PNG under ``plots/``; every number in them is in the digest's tables too."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    run = Run(run_dir)
    folder = run.path / "plots"
    folder.mkdir(exist_ok=True)
    made = []
    panels = (("kl", ("validation_kl", "train_kl_window_mean", "validation_kl_at_exactly_k"), True),
              ("count", ("active_count", "multiplier"), False),
              ("movement", ("selection_movement_from_start", "correction_recon_change_from_start", "correction_skip_norm",
                            "kept_overlap_with_topk", "output_share_from_bypass"), False))
    for name, metrics, log_y in panels:
        present = [m for m in metrics if not run.series(m).empty]
        if not present:
            continue
        fig, axes = plt.subplots(len(present), 1, figsize=(7, 2.2 * len(present)), sharex=True, squeeze=False)
        for ax, metric in zip(axes[:, 0], present):
            s = run.series(metric)
            ax.plot(s.index.to_numpy() + 1, s.to_numpy(), marker=".", markersize=3, linewidth=1)
            ax.set_xscale("log")
            if log_y:
                ax.set_yscale("log")
            ax.set_ylabel(metric, fontsize=7)
        axes[-1, 0].set_xlabel("optimiser steps taken + 1")
        fig.suptitle(run.id, fontsize=8)
        fig.tight_layout()
        path = folder / f"{name}.png"
        fig.savefig(path, dpi=110)
        plt.close(fig)
        made.append(path)
    layered = [m for m in PER_LAYER if run.by_layer(m)]
    if layered:
        fig, axes = plt.subplots(len(layered), 1, figsize=(7, 1.6 * len(layered)), sharex=True, squeeze=False)
        for ax, metric in zip(axes[:, 0], layered):
            values = run.by_layer(metric)
            ax.bar(list(values), list(values.values()))
            ax.set_ylabel(metric, fontsize=6)
        axes[-1, 0].set_xlabel("layer")
        fig.suptitle(f"{run.id}: final values by layer", fontsize=8)
        fig.tight_layout()
        path = folder / "layers.png"
        fig.savefig(path, dpi=110)
        plt.close(fig)
        made.append(path)
    return made
