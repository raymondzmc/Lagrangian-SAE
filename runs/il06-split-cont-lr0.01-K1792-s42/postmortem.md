# Postmortem: il06-split-cont-lr0.01-K1792-s42

Sections 1 to 6 were written from `digest.md` and `scripts/logq.py` before this run's test KL was read. (o) is observed, (i) is inferred. "digest c" means section c of this run's digest; a logq citation gives the metric and step.

## 1. Health

- (o) Count exactly K at every token. No non-finite value.
- (o) Final slope -1.6% over the last 20% of tokens.
- (o) Validation 2.0% below training.

## 2. Timeline

- (o) The shifts reach 90% of their movement at step 650; the probe KL falls from 0.422 to 0.374 without rising [probe validation_kl].

## 3. Comparison

- (o) **0.3859 at exactly K against the continued baseline's 0.3996: 3.4% lower, not distinguishable.**

## 4. Predictions

- At step 0 identical to the continued baseline: **confirmed** (0.422).
- D2 works from a warm start, at least 4.3% below the continued baseline: **not met** (3.4%).
- Within 4.3% of it: **confirmed**.

## 5. Where the gap comes from

- (o) By layer: 21 to 164 a layer, the same split D2 learns from the start.

## 6. Surprises

- (o) From a warm start the split is again learned quickly and again worth little, as from the start (under 2%).

## 7. Verdict

- **discard.** Test KL 0.3839: 3.6% below the continued baseline (0.3984), not distinguishable. D2 from the finished baseline is discarded as from the start.
