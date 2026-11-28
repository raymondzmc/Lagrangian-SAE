# Postmortem: il06-joint-layerthr-fresh-b1-K1792-s42

Sections 1 to 6 were written from `digest.md` and `scripts/logq.py` before this run's test KL was read. (o) is observed, (i) is inferred. "digest c" means section c of this run's digest; a logq citation gives the metric and step.

## 1. Health

- (o) Count 0.3% over K at the end (1,797); the scale for exactly K is 1.00.
- (o) No non-finite value; 7 spike windows.
- (o) **Under-trained:** validation_kl falls by 4.6% over the last 20% of tokens.
- (o) Validation 1.8% below training.

## 2. Timeline

- (o) The 28 thresholds reach 90% of their movement at step 460; the re-mixing matrix at 2,350 [review table].

## 3. Comparison

- (o) **0.3906 at exactly K: 9.3% below the baseline, 2.6% above the old joint arm (not distinguishable from it), 9.1% above the cut-off thresholds.**
- (o) Against the learned split with the same count at every token (`il06-split-lr0.01-fresh-b1-K1792-s42`, 0.4221): 7.5% lower. The two keep the largest magnitudes inside each layer and learn a split of the same shape (19 to 154 a layer here, 19 to 179 there); they differ in that here the count varies from token to token (spread 344 around 1,792).
- References at seed 42, 40,000 fresh contexts: baseline 0.4304 (final slope -3.7% over the last 20% of tokens), old joint arm 0.3807 (-4.9%), cut-off thresholds at rate 0.005 0.3581 (-5.3%). Noise line for one seed: 4.3%.

## 4. Predictions

- Share inside own-count top-k 1.00 throughout: **confirmed**.
- Within 4.3% of the old joint arm, so per-neuron thresholds add nothing over a split and a free count: **confirmed for the old arm** (2.6%); **not for the cut-off thresholds**, which are 8.3% below this run.
- More than 4.3% above the old joint arm: **refuted**.

## 5. Where the gap comes from

- (o) By position against the baseline: 0.531 against 0.631 on positions 1 to 15, 0.363 against 0.398, 0.390 against 0.418, 0.357 against 0.410 after. By token: 0.357 against 0.369 after frequent tokens, 0.395 against 0.472 after rare ones [logq, step 5000]. Most of the gain is after rare tokens and at the start of a context.

## 6. Surprises

- (o) **A count that may vary by token is worth about 7.5% by itself** at 64 a layer (this run against D2), and the split of K across layers with a fixed count per token is worth under 2% (D2 against the baseline). Explanation V of round 3 is supported and S is refuted.
- (o) The thresholds' half-batch sign agreement is 0.64 here: 28 numbers have a clear gradient.

## 7. Verdict

- **discard.** Test KL at exactly K 0.3873 at 40,000 contexts: 9.6% below the baseline (0.4282), 2.8% above the old joint arm (not distinguishable), 8.5% above the cut-off thresholds (0.3570); final slopes -4.6% (this run), -3.7% (baseline), at matched tokens; all are under-trained (Amendment 1, C). Discarded as the method: the per-neuron cut-off thresholds are better by more than the noise. Its finding is kept: a split and a count free to vary by token, with magnitude ranking forced, give 9% to 10%.
