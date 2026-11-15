"""Readouts added for stage 3a of the plan of 2026-11-14.

Two scores of a dictionary's decoder from "Sparse but Wrong" (arXiv 2508.16560), both read as lower is better
across dictionaries that differ in L0:

- the Nth decoder projection score of its first version (section 3.2): with Z = (x - b_dec) W_dec^T over a batch of b
  inputs, the value at index n * b of all of Z's entries sorted in descending order. The paper takes n "sufficiently
  larger than a reasonable guess at the correct L0" and up to about half the number of latents. Averaged over batches;
- the decoder pairwise cosine similarity of its later versions (equation 4): the mean absolute cosine over all
  distinct pairs of decoder directions.

Sparse probing in the manner of SAEBench, kept small: a text is one vector, the mean of the dictionary's activations
over its positions; for a binary task the k latents whose class means differ most on the training texts are kept
and a logistic probe is fitted on them alone.
"""

import torch


@torch.no_grad()
def decoder_pairwise_cosine(rows: torch.Tensor, chunk: int = 4096) -> float:
    rows = torch.nn.functional.normalize(rows.double(), dim=1)
    h = rows.shape[0]
    total = 0.0
    for start in range(0, h, chunk):
        total += float((rows[start:start + chunk] @ rows.T).abs().sum())
    return (total - h) / (h * (h - 1))  # the diagonal is h ones; each distinct pair was counted twice, as was the divisor


@torch.no_grad()
def decoder_projection_score(dictionary, batches: list[torch.Tensor], n: int) -> float:
    """``batches`` are the site's activations, [tokens, width] each, in the model's units."""
    rows = dictionary._rows()
    scores = []
    for x in batches:
        projections = ((x / dictionary.in_scale - dictionary.b_dec) @ rows.T).flatten()
        scores.append(float(projections.kthvalue(projections.numel() - n * x.shape[0]).values))
    return sum(scores) / len(scores)


def probe_accuracy(x_train: torch.Tensor, y_train: torch.Tensor, x_test: torch.Tensor, y_test: torch.Tensor,
                   l2: float = 1e-3) -> float:
    """Test accuracy of a logistic probe fitted on standardised features by L-BFGS."""
    x_train, x_test = x_train.double().cpu(), x_test.double().cpu()
    y_train, y_test = y_train.double().cpu(), y_test.double().cpu()
    mean, sd = x_train.mean(0), x_train.std(0).clamp(min=1e-8)
    x_train, x_test = (x_train - mean) / sd, (x_test - mean) / sd
    weight = torch.zeros(x_train.shape[1], dtype=torch.float64, requires_grad=True)
    bias = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([weight, bias], max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(x_train @ weight + bias, y_train) + l2 * weight.pow(2).sum()
        loss.backward()
        return loss

    with torch.enable_grad():
        optimizer.step(closure)
    with torch.no_grad():
        return float((((x_test @ weight + bias) > 0).double() == y_test).double().mean())


def sparse_probe(x_train: torch.Tensor, y_train: torch.Tensor, x_test: torch.Tensor, y_test: torch.Tensor, ks=(1, 2, 5)) -> dict:
    """For each k: the k latents with the largest absolute difference in class means on the training rows (largest
    first), and the test accuracy of a probe on those latents only."""
    difference = (x_train[y_train == 1].mean(0) - x_train[y_train == 0].mean(0)).abs()
    order = difference.argsort(descending=True)
    out = {}
    for k in ks:
        latents = order[:k]
        out[k] = {"latents": latents.tolist(), "accuracy": probe_accuracy(x_train[:, latents], y_train, x_test[:, latents], y_test)}
    return out


# ------------------------------------------------------------------------- probing a model's texts

PROBE_DATASETS = {
    # name: (repository on the Hugging Face hub, split, text column, label column); both are public
    "ag_news": ("fancyzhx/ag_news", "train", "text", "label"),
    "bias_in_bios": ("LabHC/bias_in_bios", "train", "hard_text", "profession"),
}
PROBE_ROWS = 20000      # the first rows of each split are all that is read
PROBE_CLASSES = 5       # the most frequent labels among those rows, at most
PROBE_PER_CLASS = 750   # texts of the class, and as many of the others: 500 to fit the probe and 250 to score it
PROBE_TOKENS = 128
PROBE_MIN_TOKENS = 8


def binary_task(labels: list[int], positive: int, per_class: int, test_share: float) -> dict | None:
    """Row indices and 0/1 targets for "is this the positive class": the first ``per_class`` rows of the class and the
    first ``per_class`` of the others, each split in row order into train and test. None if either side is short."""
    yes = [i for i, label in enumerate(labels) if label == positive][:per_class]
    no = [i for i, label in enumerate(labels) if label != positive][:per_class]
    if len(yes) < per_class or len(no) < per_class:
        return None
    n_test = round(test_share * per_class)
    n_train = per_class - n_test
    return {"train": (yes[:n_train] + no[:n_train], [1] * n_train + [0] * n_train),
            "test": (yes[n_train:] + no[n_train:], [1] * n_test + [0] * n_test)}


@torch.no_grad()
def pooled_features(model, dictionary, site, texts: list[list[int]], first: int, device: str, batch_texts: int = 64):
    """Per text (a list of token ids): the mean over its positions from ``first`` on of the dictionary's activations
    and of the site's activations. Texts are padded on the right within a batch; with causal attention the padding
    cannot reach the positions before it, and it is left out of the mean."""
    from lsae.data.activations import read_site

    latents, residual = [], []
    for start in range(0, len(texts), batch_texts):
        chunk = texts[start:start + batch_texts]
        longest = max(len(t) for t in chunk)
        tokens = torch.zeros(len(chunk), longest, dtype=torch.long, device=device)
        mask = torch.zeros(len(chunk), longest, device=device)
        for row, text in enumerate(chunk):
            tokens[row, :len(text)] = torch.tensor(text, device=device)
            mask[row, first:len(text)] = 1.0
        x, _ = read_site(model, site, tokens)
        _, acts = dictionary.reconstruct(x.reshape(-1, x.shape[-1]))
        acts = acts.reshape(len(chunk), longest, -1)
        weight = (mask / mask.sum(1, keepdim=True)).unsqueeze(-1)
        latents.append((acts * weight).sum(1).cpu())
        residual.append((x * weight).sum(1).cpu())
    return torch.cat(latents), torch.cat(residual)


def probing(model, dictionary, site, first: int, device: str, ks=(1, 2, 5)) -> dict:
    """Sparse probing of ``dictionary`` on the tasks of ``PROBE_DATASETS``: per task the accuracy of a probe on the top
    k latents and of a probe on the site's own activations, and their means over tasks."""
    import datasets
    from huggingface_hub import HfApi

    tasks, sources = {}, {}
    for name, (repository, split, text_column, label_column) in PROBE_DATASETS.items():
        sources[name] = {"repository": repository, "revision": HfApi().dataset_info(repository).sha, "split": split}
        rows = datasets.load_dataset(repository, split=split, revision=sources[name]["revision"]).select(range(PROBE_ROWS))
        kept, labels = [], []
        for text, label in zip(rows[text_column], rows[label_column]):
            ids = model.to_tokens(text, prepend_bos=False)[0, :PROBE_TOKENS].tolist()
            if len(ids) >= PROBE_MIN_TOKENS:
                kept.append(ids)
                labels.append(int(label))
        frequent = sorted(set(labels), key=lambda label: (-labels.count(label), label))[:PROBE_CLASSES]
        for positive in frequent:
            task = binary_task(labels, positive, PROBE_PER_CLASS, test_share=1 / 3)
            if task is None:
                continue
            (train_rows, y_train), (test_rows, y_test) = task["train"], task["test"]
            z_train, x_train = pooled_features(model, dictionary, site, [kept[i] for i in train_rows], first, device)
            z_test, x_test = pooled_features(model, dictionary, site, [kept[i] for i in test_rows], first, device)
            y_train, y_test = torch.tensor(y_train, dtype=torch.float64), torch.tensor(y_test, dtype=torch.float64)
            found = sparse_probe(z_train, y_train, z_test, y_test, ks)
            tasks[f"{name}/{positive}"] = {**{f"top{k}": found[k]["accuracy"] for k in ks},
                                           "latents": found[max(ks)]["latents"],
                                           "site": probe_accuracy(x_train, y_train, x_test, y_test)}
    keys = [f"top{k}" for k in ks] + ["site"]
    return {"tasks": tasks, "sources": sources,
            "mean": {key: sum(task[key] for task in tasks.values()) / len(tasks) for key in keys}}


def read_readouts(run_dir, model=None, split: str = "val", batches: int = 10, probe: bool = True) -> dict:
    """The decoder scores and (unless ``probe`` is false) sparse probing of a finished run, written to
    ``readouts.json`` in its directory. The projection score is taken at an eighth and at half of the latents."""
    import json
    from pathlib import Path

    import numpy as np

    from lsae.data.activations import read_site
    from lsae.run import load_run

    cfg, store, model, dictionary = load_run(run_dir, model)
    first = 1 if cfg.data.drop_first_position else 0
    rows = store.rows(getattr(cfg.data, split))
    contexts = cfg.eval.batch_contexts
    held_out = []
    with torch.no_grad():
        for start in list(range(0, rows.shape[0] - contexts + 1, contexts))[:batches]:
            tokens = torch.from_numpy(np.array(rows[start:start + contexts], dtype=np.int64)).to(cfg.run.device)
            x, _ = read_site(model, cfg.site, tokens)
            held_out.append(x[:, first:].reshape(-1, x.shape[-1]))
        out = {"run": cfg.run.name, "decoder_pairwise_cosine": decoder_pairwise_cosine(dictionary._rows()),
               "decoder_projection_score": {str(n): decoder_projection_score(dictionary, held_out, n)
                                            for n in (dictionary.n // 8, dictionary.n // 2)}}
    if probe:
        out["probing"] = probing(model, dictionary, cfg.site, first, cfg.run.device)
    (Path(run_dir) / "readouts.json").write_text(json.dumps(out, indent=2) + "\n")
    return out
