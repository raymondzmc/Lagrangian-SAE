# Postmortem: il06-joint-cut-lr0.02-K4312-s42

Sections 1 to 6 were written from `digest.md` and `scripts/logq.py` before this run's test KL was read. (o) is observed, (i) is inferred. "digest c" means section c of this run's digest; a logq citation gives the metric and step.

## 1. Health

- (o) Count 0.5% under K (4293), within 1% from step 4,250. No non-finite value; 18 spike windows.
- (o) **Under-trained:** validation_kl falls by 3.31% over the last 10% of steps [digest c].
- (o) Validation 3.3% below training.

## 2. Timeline

- (o) Thresholds at 90% of their movement at step 1,100, re-mixing and bypass matrices at 2,050 [digest e].

## 3. Comparison

- (o) **0.277 at exactly K: 10.4% below the baseline, 6.7% below the joint arm** [digest d]. 3.0% above the same arm at rate 0.005.
- (o) Final slopes: this run -3.31%, the baseline -2.51%.
- Baseline `il06-topk-rcorr-K4312-s42`: 0.309 at exactly K; probe KL 0.435, 0.375, 0.294 at steps 1,450, 2,700, 5,000; final slope -2.5% over the last 10% of steps.

## 4. Predictions

- At step 0 it is a magnitude cut-off: **confirmed** (same start as the 0.005 run).
- F true, below the joint arm and at least 5% below the baseline: **confirmed on this seed**.
- Share inside own-count top-k above 0.9 at the end: **refuted** (0.825).
- Reaches the count within 1%: **confirmed**.

## 5. Where the gap comes from

- (o) By layer: counts 85 to 282. By position: 0.387 on positions 1 to 15 (baseline 0.422), 0.25 to 0.26 after. By token: 0.238 after frequent tokens, 0.286 after rare [logq, step 5000].

## 6. Surprises

- (o) At four times the rate the thresholds move 1.8 times as far and end 3% worse than at 0.005: the same direction as G's runs (lower rate, better).
- (i) One seed. The provisional spread at 5% (three seeds of 26 Nov) is 1.4% of the baseline's KL, so a single-seed difference under about 4.3% is not distinguishable; B1's own measurement replaces this.

## 7. Verdict

- **inconclusive.** Test KL 0.2749, 10.5% below the baseline (final slopes -3.31% and -2.51%). No verdict on the method is taken from it under Amendment 1 (C): it is one seed, at the old 5% setting, and both arms are under-trained. The lower rate (0.005) is the one carried forward.
