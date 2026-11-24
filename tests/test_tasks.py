"""Stage B (plan of 23 Nov): scoring a task's answer choices through a masked model."""
import pytest
import torch

from lsae.evaluation import tasks

from helpers import tiny_model, unsettled
from test_mask import thresholds


def plain(model):
    def logits_fn(batch):
        return model(batch), None
    return logits_fn


def pairs(seed=0, n=7):
    g = torch.Generator().manual_seed(seed)
    out = []
    for i in range(n):
        context = torch.randint(0, 40, (3 + int(torch.randint(0, 6, (1,), generator=g)),), generator=g).tolist()
        answer = torch.randint(0, 40, (1 + i % 3,), generator=g).tolist()
        out.append((context, answer))
    return out


def test_padding_on_the_right_does_not_change_a_sequences_score():
    model = unsettled(tiny_model())
    together = tasks.score_continuations(plain(model), pairs(), batch=4, pad_id=0)
    alone = tasks.score_continuations(plain(model), pairs(), batch=1, pad_id=0)
    assert [r["logprob"] for r in together["scores"]] == pytest.approx([r["logprob"] for r in alone["scores"]], abs=1e-4)
    assert [r["greedy"] for r in together["scores"]] == [r["greedy"] for r in alone["scores"]]


def test_a_score_is_the_sum_of_the_answers_token_log_probabilities():
    model = unsettled(tiny_model())
    context, answer = [5, 6, 7], [8, 9]
    r = tasks.score_continuations(plain(model), [(context, answer)], batch=1, pad_id=0)["scores"][0]
    logp = model(torch.tensor([context + answer])).log_softmax(-1)[0]
    assert r["logprob"] == pytest.approx(float(logp[2, 8] + logp[3, 9]), abs=1e-5)


def test_the_realised_count_is_taken_over_real_tokens_only_and_not_the_first_position():
    model = unsettled(tiny_model())
    m = thresholds(model, active=16.0)

    def masked(batch):
        logits, counts = m.masked_logits(batch)
        return logits, counts.sum(-1)
    seqs = [([1, 2, 3, 4, 5, 6], [7]), ([1, 2], [3])]
    both = tasks.score_continuations(masked, seqs, batch=2, pad_id=0)
    one = tasks.score_continuations(masked, seqs[:1], batch=1, pad_id=0)
    two = tasks.score_continuations(masked, seqs[1:], batch=1, pad_id=0)
    assert both["tokens"] == one["tokens"] + two["tokens"] == 6 + 2            # 7 and 3 tokens, less the first of each
    assert both["active"] == pytest.approx((one["active"] * one["tokens"] + two["active"] * two["tokens"]) / both["tokens"], rel=1e-5)


def test_generation_continues_each_prompt_and_scores_the_text_under_the_original_model():
    model = unsettled(tiny_model())
    prompts = torch.randint(0, 40, (6, 2), generator=torch.Generator().manual_seed(0))   # the tiny model reads 12 positions
    r = tasks.generate_and_score(plain(model), plain(model), prompts, new_tokens=8, batch=4, seed=0)
    assert r["continuations"] == 6 and r["new_tokens"] == 8 and r["original_loss"] > 0 and 0 <= r["repeated_4gram_rate"] <= 1
    again = tasks.generate_and_score(plain(model), plain(model), prompts, new_tokens=8, batch=4, seed=0)
    assert again["original_loss"] == pytest.approx(r["original_loss"])          # the same seed, the same text


def test_the_repetition_rate_counts_four_grams_seen_before_in_the_same_continuation():
    assert tasks.repeated_ngram_rate([[1, 2, 3, 4, 1, 2, 3, 4]], 4) == pytest.approx(1 / 5)   # five 4-grams, the last a repeat
    assert tasks.repeated_ngram_rate([[1, 2, 3, 4, 5, 6, 7, 8]], 4) == 0.0
    assert tasks.repeated_ngram_rate([[7] * 8], 4) == pytest.approx(4 / 5)
