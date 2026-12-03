# Postmortem: il17-topk-pub-reconskip-fresh-b1-K1792-s42

The published bypass form at 64 a layer on Qwen3-1.7B (20,000 contexts, 4 an update), against tuned top-k
`il17-topk-rcorr-fresh-b1-lr0.0001-K1792-s42`. Sections 1 to 6 written before the test number was read.

## 1. Health (observed, digest c)

Count exactly K. Two spike windows. Not improving at the end: validation KL changes by +2.01% of itself over the last
10% of steps (tuned: -4.34%). Training KL above validation by 8.5% (both arms show this gap on this model).

## 2. Timeline

Fast early fall (5.5 to 0.84 nats by step 220), slow after (0.682 at 800, 0.573 at 2,700, 0.559 at 5,000 on the probe
batch).

## 3. Comparison (observed, digest f of both)

Ahead of tuned top-k from step 220 to the middle (0.709 against 0.731 at 420; 0.573 against 0.600 at 2,700); behind at
the end (0.559 against 0.510 on the probe batch; validation at K 0.6029 against 0.5480, +10.0%). The tuned run keeps
falling in its last half as its rate decays. Bypass share 0.064 at the end (tuned 0.023).

## 4. Predictions (hypothesis.md)

- validation KL 1.00 to 1.15 times the tuned baseline's (0.548 to 0.630), below the form without the bypass:
  **first part confirmed** (1.100 times); **second refuted**: above the form without the bypass (0.5910).
- FVU below the tuned baseline's 0.468: **confirmed**: 0.307.
- KL weight settles within 500 steps; training KL still falling at the end: **refuted on the second part**.
- Muon trains: **confirmed**.

## 5. Where the gap comes from (inferred)

The schedule, as on Qwen3-0.6B: no decay, a plateau in the last tenth. The bypass form being worse than the form
without it is within the 14% one-seed noise line of this model and is not read.

## 6. Surprises

The ordering of the two published forms flips from Qwen3-0.6B (bypass better by 14%) to Qwen3-1.7B (bypass worse by
2%), inside this model's noise.

## 7. Verdict

Reference. Tuned top-k stays the comparator at 64 a layer on Qwen3-1.7B. Test KL 0.6036 (tuned 0.5475).
