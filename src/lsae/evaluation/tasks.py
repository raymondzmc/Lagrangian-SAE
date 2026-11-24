"""Stage B of the plan of 23 Nov: benchmark tasks scored through a masked model.

A multiple-choice task is scored as the harness does it: each answer choice is a continuation of the question's
context, and its score is the sum of the continuation tokens' log-probabilities. ``score_continuations`` does that for
any function from a batch of tokens to logits (and, for a mask, the number of neurons kept at each position), so the
same code scores the unmasked model, a mask and a mask with a correction. Sequences of different lengths share a
batch by padding on the right: these models attend only to earlier positions, so a padded position cannot change an
earlier one, and padded positions are left out of every score and count.

``masked_lm`` wraps it as the model class of the standard harness (lm-eval), imported only when asked for.
"""

from __future__ import annotations

import torch


@torch.no_grad()
def score_continuations(logits_fn, sequences: list[tuple[list[int], list[int]]], batch: int, pad_id: int,
                        device: str | torch.device = "cpu", max_length: int | None = None) -> dict:
    """``sequences``: (context tokens, continuation tokens). Returns each one's summed log-probability and whether
    the continuation is the greedy choice at every step, in the order given; and, when ``logits_fn`` returns counts
    ([contexts, positions]), the mean number of neurons kept per real token after the first position (``active``,
    over ``tokens`` tokens). A sequence longer than ``max_length`` keeps its last ``max_length`` tokens."""
    order = sorted(range(len(sequences)), key=lambda i: -(len(sequences[i][0]) + len(sequences[i][1])))
    scores: list[dict | None] = [None] * len(sequences)
    kept, tokens = 0.0, 0
    for start in range(0, len(order), batch):
        group = order[start:start + batch]
        rows = []
        for i in group:
            context, continuation = sequences[i]
            ids = list(context) + list(continuation)
            if max_length is not None and len(ids) > max_length:
                ids = ids[-max_length:]
            rows.append((ids, min(len(continuation), len(ids) - 1)))
        width = max(len(ids) for ids, _ in rows)
        block = torch.full((len(rows), width), pad_id, dtype=torch.long)
        for r, (ids, _) in enumerate(rows):
            block[r, :len(ids)] = torch.tensor(ids, dtype=torch.long)
        block = block.to(device)
        logits, counts = logits_fn(block)
        logp = logits.log_softmax(-1)
        for r, (i, (ids, n)) in enumerate(zip(group, rows)):
            length = len(ids)
            positions = torch.arange(length - n - 1, length - 1, device=logp.device)   # each predicts the next token
            targets = block[r, length - n:length]
            picked = logp[r, positions, targets]
            scores[i] = {"logprob": float(picked.sum()), "greedy": bool((logp[r, positions].argmax(-1) == targets).all())}
            if counts is not None:
                kept += float(counts[r, 1:length].sum())
                tokens += length - 1
    out = {"scores": scores}
    if tokens:
        out.update({"active": kept / tokens, "tokens": tokens})
    return out


def masked_lm(logits_fn, tokenizer, batch: int, pad_id: int, device, max_length: int):
    """The harness's model class over ``logits_fn``: log-likelihood requests only (multiple-choice tasks need no
    more). ``usage`` collects the count of kept neurons over everything scored since it was last cleared."""
    from lm_eval.api.model import LM

    class Masked(LM):
        def __init__(self):
            super().__init__()
            self.usage = {"kept": 0.0, "tokens": 0}

        def _encode(self, text: str) -> list[int]:
            return tokenizer.encode(text, add_special_tokens=False)

        def loglikelihood(self, requests):
            sequences = []
            for request in requests:
                context, continuation = request.args
                context_ids = self._encode(context) if context else [pad_id]
                sequences.append((context_ids, self._encode(continuation)))
            result = score_continuations(logits_fn, sequences, batch, pad_id, device, max_length)
            if "tokens" in result:
                self.usage["kept"] += result["active"] * result["tokens"]
                self.usage["tokens"] += result["tokens"]
            return [(s["logprob"], s["greedy"]) for s in result["scores"]]

        def loglikelihood_rolling(self, requests):
            raise NotImplementedError("the task list has no perplexity task")

        def generate_until(self, requests):
            raise NotImplementedError("the task list has no generative task")

    return Masked()


def repeated_ngram_rate(sequences: list[list[int]], n: int = 4) -> float:
    """The share of n-grams that already occurred earlier in the same sequence, over all sequences."""
    repeated = total = 0
    for sequence in sequences:
        seen = set()
        for i in range(len(sequence) - n + 1):
            gram = tuple(sequence[i:i + n])
            repeated += gram in seen
            seen.add(gram)
            total += 1
    return repeated / total if total else 0.0


@torch.no_grad()
def generate_and_score(logits_fn, original_fn, prompts: torch.Tensor, new_tokens: int, batch: int, seed: int,
                       device: str | torch.device = "cpu") -> dict:
    """Free continuations: each row of ``prompts`` is continued by ``new_tokens`` tokens sampled from ``logits_fn``'s
    distribution (temperature 1, one generator seeded with ``seed``). Scored by the original model's mean loss on
    the continuation tokens, given the prompt and what was generated before, and by the rate of repeated 4-grams."""
    generator = torch.Generator().manual_seed(seed)
    loss, tokens, texts = 0.0, 0, []
    for start in range(0, prompts.shape[0], batch):
        sequence = prompts[start:start + batch].to(device)
        width = sequence.shape[1]
        for _ in range(new_tokens):
            probabilities = logits_fn(sequence)[0][:, -1].float().softmax(-1).cpu()
            choice = torch.multinomial(probabilities, 1, generator=generator).to(device)
            sequence = torch.cat([sequence, choice], dim=1)
        logp = original_fn(sequence)[0].log_softmax(-1)
        picked = logp[:, width - 1:-1].gather(-1, sequence[:, width:, None])[..., 0]
        loss += float(-picked.sum())
        tokens += picked.numel()
        texts += sequence[:, width:].tolist()
    return {"continuations": len(texts), "new_tokens": new_tokens, "original_loss": loss / tokens,
            "repeated_4gram_rate": repeated_ngram_rate(texts, 4)}
