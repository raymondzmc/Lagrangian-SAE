# Postmortem: il06-scaled-lr0.01-K4312-s42

Sections 1 to 6 were written from `digest.md` and `scripts/logq.py` before this run's test KL was read. (o) is observed, (i) is inferred. "digest c" means section c of this run's digest; a logq citation gives the metric and step.

## 1. Health

- (o) Count exact at every token (4312). No non-finite value.
- (o) Final slope -0.95% over the last 10% of steps. Not improving by the rule.
- (o) Validation below training.

## 2. Timeline

- (o) The scales keep moving until about step 3,400 to 3,550, well after the correction (2,100 to 2,200) [digest e].

## 3. Comparison

- (o) **0.339 at exactly K: 9.6% above the baseline** [digest d]. The three rates order as 0.003 < 0.01 < 0.03: the further the scales move, the worse the run.
- (o) Probe KL level with the baseline to step 1,450 at the two lower rates (0.435 and 0.438 against 0.435) and behind it after; at 0.03 behind from the start (0.531 against 0.462 at step 220) [probe validation_kl].
- Baseline `il06-topk-rcorr-K4312-s42`: 0.309 at exactly K; probe KL 0.435, 0.375, 0.294 at steps 1,450, 2,700, 5,000; final slope -2.5% over the last 10% of steps.

## 4. Predictions

- Step 0 is the baseline: **confirmed** (1.64, overlap with top-k 1.00).
- F true, below the joint arm and 5% below the baseline: **refuted**.
- F false by noise, above the baseline with overlap with top-k falling: **confirmed**. The log scales move by 0.858 on average and the share of kept neurons inside top-k falls to 0.763.
- Sign agreement near 0.50: observed (0.50); B2 has since replaced that measure.

## 5. Where the gap comes from

- (o) Worse than the baseline at every position and after both kinds of token; the loss is largest after rare tokens (for example 0.365 against 0.325 at rate 0.01) [logq, step 5000].

## 6. Surprises

- (o) A trained scale inside a fixed-count top-k, with this gradient estimate, only does harm: the scales drift and the kept set leaves top-k without any gain. The cut-off thresholds, which start from the same ranking, gain 10% to 13%. The two differ in the count (exact at every token here, free there), in the split across layers (uniform here, learned there), and in how the gradient is taken. Which of these matters is not separated by this round (i).
- (i) One seed. The provisional spread at 5% (three seeds of 26 Nov) is 1.4% of the baseline's KL, so a single-seed difference under about 4.3% is not distinguishable; B1's own measurement replaces this.

## 7. Verdict

- **discard.** Test KL 0.3371, 9.8% above the baseline. Discarded.
