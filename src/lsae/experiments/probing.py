"""Sparse probing on the 113 binary datasets of Kantamneni et al. (2025), on a model's MLP neurons
(plans/archive/2026-11-25-qwen3.md, section 4). The procedure is sae-probes' (version 0.4.2): activations at the last token,
the k units with the largest absolute gap in class means on the training split, a logistic regression on those k
with its regularisation chosen on held-out training rows, test AUC.

What is ours: the units are the MLP neurons of every layer together, at the value the sparse model uses (a kept
neuron's activation, a dropped neuron's off value); prompts are cut from the left to the masks' context length; and
the split takes as many balanced training rows as a dataset has (sae-probes fails on a dataset with too few of a class).
"""

import csv
import math
from pathlib import Path

import numpy as np
import torch

from lsae.data.fused import forward

KS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)
MAX_ROWS, MAX_TRAIN, MIN_TEST, SPLIT_SEED = 5000, 1024, 100, 42
CS = np.logspace(5, -5, 10)   # sae-probes' grid of inverse regularisation strengths


# ------------------------------------------------------------------------------------------- data


def binary_datasets(root: Path) -> list[tuple[str, Path]]:
    """(name, file) of every binary classification dataset in the master list under ``root``, in its order."""
    csv.field_size_limit(10 ** 9)
    with open(root / "MASTER.csv", newline="", encoding="utf-8") as handle:
        rows = [r for r in csv.DictReader(handle) if r["Data type"] == "Binary Classification"]
    return [(Path(r["Dataset save name"]).stem, root / r["Dataset save name"]) for r in rows]


def read_dataset(path: Path) -> tuple[list[str], np.ndarray]:
    """The first ``MAX_ROWS`` prompts and their targets as 0 and 1 (the sorted order of the two target values)."""
    csv.field_size_limit(10 ** 9)
    with open(path, newline="", encoding="utf-8") as handle:
        rows = [r for _, r in zip(range(MAX_ROWS), csv.DictReader(handle))]
    values = sorted({r["target"] for r in rows})
    if len(values) != 2:
        raise ValueError(f"{path.name}: {len(values)} target values")
    return [r["prompt"] for r in rows], np.array([values.index(r["target"]) for r in rows])


def split(y: np.ndarray, seed: int = SPLIT_SEED) -> tuple[np.ndarray, np.ndarray]:
    """Train and test row indices. Training: ``min(len - 100, 1024)`` rows, half of each class, or as many balanced
    rows as the rarer class allows while leaving it in the test split. Test: every other row."""
    rng = np.random.default_rng(seed)
    wanted = min(len(y) - MIN_TEST, MAX_TRAIN)
    classes = [rng.permutation(np.where(y == c)[0]) for c in (0, 1)]
    each = min(math.ceil(wanted / 2), min(len(c) for c in classes) - MIN_TEST // 4)
    if each < 2:
        raise ValueError("too few rows of a class to split")
    train = rng.permutation(np.concatenate([c[:each] for c in classes]))
    test = rng.permutation(np.concatenate([c[each:] for c in classes]))
    return train, test


# ------------------------------------------------------------------------------------------- activations


def tokenize(tokenizer, prompts: list[str], max_tokens: int) -> list[list[int]]:
    """Token ids of each prompt, the last ``max_tokens`` of them (the label's information is at the end)."""
    return [ids[-max_tokens:] for ids in tokenizer(prompts, add_special_tokens=False)["input_ids"]]


@torch.no_grad()
def last_token_units(model, mask, ids: list[list[int]], batch_tokens: int, device, pad: int = 0) -> torch.Tensor:
    """[prompts, layers x neurons], half precision: every MLP neuron at each prompt's last token, in the unmasked
    model (``mask`` None) or at the value the masked model uses (with its correction applied downstream, if it has
    one). Prompts are batched by length and padded on the right, which a causal model's earlier positions do not see."""
    order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
    out = None
    start = 0
    while start < len(order):
        longest, stop = len(ids[order[start]]), start
        while stop < len(order) and (stop - start + 1) * max(longest, len(ids[order[stop]])) <= max(batch_tokens, len(ids[order[stop]])):
            longest = max(longest, len(ids[order[stop]]))
            stop += 1
        rows = order[start:stop]
        tokens = torch.full((len(rows), longest), pad, dtype=torch.long, device=device)
        for j, i in enumerate(rows):
            tokens[j, :len(ids[i])] = torch.tensor(ids[i], device=device)
        last = torch.tensor([len(ids[i]) - 1 for i in rows], device=device)
        pick = torch.arange(len(rows), device=device)
        kept = {}

        def visit(layer: int, acts: torch.Tensor) -> torch.Tensor:
            used = acts if mask is None else mask._mask_layer(layer, acts, None, training=False)[0]
            kept[layer] = used[pick, last].to(torch.float16)
            return used

        correct = mask._correct if mask is not None and mask.cfg.correction is not None else None
        # every block is run and the pass stops before the unembedding: the logits are not needed
        forward(model, tokens, mlp_post=visit, capture={(model.cfg.n_layers - 1, "mlp_post")}, logits=False,
                **({"mlp_out": correct} if correct else {}))
        block = torch.cat([kept[layer] for layer in sorted(kept)], dim=1)
        if out is None:
            out = torch.empty(len(ids), block.shape[1], dtype=torch.float16, device=device)
        out[torch.tensor(rows, device=device)] = block
        start = stop
    return out


# ------------------------------------------------------------------------------------------- the probe


def ranked_units(x_train: torch.Tensor, y_train: np.ndarray, n: int) -> torch.Tensor:
    """The ``n`` units with the largest absolute gap in mean activation between the two classes, largest first."""
    y = torch.as_tensor(y_train, device=x_train.device)
    gap = x_train[y == 1].float().mean(0) - x_train[y == 0].float().mean(0)
    return gap.abs().topk(min(n, gap.numel())).indices


def fit_probe(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray, y_test: np.ndarray, penalty: str = "l1",
              seed: int = 1) -> dict:
    """sae-probes' ``find_best_reg``: C chosen by AUC on the last rows of the training split (20% of them, at most
    100), then a fit on the whole training split; test AUC and accuracy."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, roc_auc_score

    def model(c):
        if penalty == "l1":
            return LogisticRegression(C=c, penalty="l1", solver="saga", random_state=seed, max_iter=1000)
        return LogisticRegression(C=c, random_state=seed, max_iter=1000)

    held = min(int(0.2 * len(y_train)), 100)
    fit_rows, val_rows = slice(0, len(y_train) - held), slice(len(y_train) - held, None)
    scores = []
    for c in CS:
        m = model(c).fit(x_train[fit_rows], y_train[fit_rows])
        scores.append(roc_auc_score(y_train[val_rows], m.predict_proba(x_train[val_rows])[:, 1]))
    best = float(CS[int(np.argmax(scores))])
    shuffle = np.random.RandomState(seed).permutation(len(y_train))
    final = model(best).fit(x_train[shuffle], y_train[shuffle])
    return {"test_auc": float(roc_auc_score(y_test, final.predict_proba(x_test)[:, 1])),
            "test_acc": float(accuracy_score(y_test, final.predict(x_test))), "val_auc": float(max(scores)), "C": best}


def prepare(units: torch.Tensor, y: np.ndarray, ks=KS, random_seed: int | None = None) -> dict:
    """One dataset's split and its ``max(ks)`` best-ranked units, as arrays a probe can be fitted on without the GPU."""
    train, test = split(y)
    x_train = units[torch.as_tensor(train, device=units.device)]
    order = ranked_units(x_train, y[train], max(ks))
    x_test = units[torch.as_tensor(test, device=units.device)]
    out = {"order": order.tolist(), "x_train": x_train[:, order].float().cpu().numpy(), "y_train": y[train],
           "x_test": x_test[:, order].float().cpu().numpy(), "y_test": y[test]}
    if random_seed is not None:   # the control: as many units drawn at random (the same draw for every model of a size)
        drawn = torch.as_tensor(np.random.default_rng(random_seed).permutation(units.shape[1])[:max(ks)], device=units.device)
        out.update({"random_order": drawn.tolist(), "random_train": x_train[:, drawn].float().cpu().numpy(),
                    "random_test": x_test[:, drawn].float().cpu().numpy()})
    return out


def fit_prepared(p: dict, ks=KS, penalty: str = "l1") -> list[dict]:
    """A probe on the first k ranked units, for each k the dataset has units for."""
    rows = []
    for k in ks:
        if k > p["x_train"].shape[1]:
            continue
        row = {"k": k, "units": p["order"][:k], "train": len(p["y_train"]), "test": len(p["y_test"]),
               **fit_probe(p["x_train"][:, :k], p["y_train"], p["x_test"][:, :k], p["y_test"], penalty)}
        if "random_train" in p:
            row["random_test_auc"] = fit_probe(p["random_train"][:, :k], p["y_train"], p["random_test"][:, :k], p["y_test"], penalty)["test_auc"]
        rows.append(row)
    return rows


def probe_dataset(units: torch.Tensor, y: np.ndarray, ks=KS, penalty: str = "l1") -> list[dict]:
    """One dataset: split, rank the units on the training rows, and fit a probe on the first k for each k."""
    return fit_prepared(prepare(units, y, ks), ks, penalty)


def summary(by_dataset: dict[str, list[dict]]) -> dict:
    """Mean test AUC over datasets at each k."""
    ks = sorted({r["k"] for rows in by_dataset.values() for r in rows})
    return {k: float(np.mean([r["test_auc"] for rows in by_dataset.values() for r in rows if r["k"] == k])) for k in ks}


def random_summary(by_dataset: dict[str, list[dict]]) -> dict:
    """Mean test AUC of the random-unit control over datasets at each k (empty if the control was not run)."""
    ks = sorted({r["k"] for rows in by_dataset.values() for r in rows if "random_test_auc" in r})
    return {k: float(np.mean([r["random_test_auc"] for rows in by_dataset.values() for r in rows if r["k"] == k])) for k in ks}


def paired(a: dict[str, list[dict]], b: dict[str, list[dict]], k: int) -> dict:
    """The mean over datasets of ``a``'s test AUC less ``b``'s at ``k``, its standard error, and the standing of
    ``a``: ahead or behind beyond two standard errors, otherwise level."""
    names = sorted(set(a) & set(b))
    auc = lambda rows: next(r["test_auc"] for r in rows if r["k"] == k)  # noqa: E731
    diffs = np.array([auc(a[n]) - auc(b[n]) for n in names])
    mean, se = float(diffs.mean()), float(diffs.std(ddof=1) / math.sqrt(len(diffs)))
    return {"datasets": len(names), "mean": mean, "se": se,
            "standing": "ahead" if mean > 2 * se else "behind" if mean < -2 * se else "level"}
