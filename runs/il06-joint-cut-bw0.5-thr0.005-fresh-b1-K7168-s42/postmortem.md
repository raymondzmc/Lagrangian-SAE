# Postmortem: il06-joint-cut-bw0.5-thr0.005-fresh-b1-K7168-s42

Round 6: the kept form (thresholds in the layer's cut-off, all from 1, rate 0.005, one-sided multiplier, the correction at 1e-4) with the kernel's width 0.5, 40,000 fresh contexts. Mask arms keep K neurons a token on average over tokens; top-k keeps the same count at every token. Sections 1 to 6 were written from the digest before this run's test KL was read. (o) observed, (i) inferred. Noise lines: 4.3% for one seed against the baseline, 2.9% for three-seed means; this arm's own data-order noise is about 0.3%.

## 1. Health

- (o) Count -0.4% from K at the end of training on the probe batch (7138); the common scale that brings the mean count to exactly K on validation rows is 1.0014; the multiplier ends at 0.0729 [digest c, d].
- (o) No non-finite value; 9 spike windows.
- (o) **Under-trained:** validation_kl changes by -3.0% over the last 20% of tokens (top-k with the correction: -5.3%).
- (o) Validation 3.3% below training over the last 10% of steps.

## 2. Timeline

- (o) Thresholds at 90% of their movement at step 750, the re-mixing matrix at 1850 (width 0.2: 800 and 1900) [digest e].

## 3. Comparison

- (o) **0.2271 at K on average (256 a layer, seed 42): -13.1% against this seed's top-k with the correction (0.2612), +0.5% against the same run at width 0.2 (0.2260)**, at matched tokens.

## 4. Predictions

- Not worse than the run at width 0.2 at this count (0.2260) by more than 1%: **confirmed** (+0.5%).

## 5. Where the gap comes from

- (o) By token against the run at width 0.2: 0.194 against 0.196 after frequent tokens, 0.233 against 0.218 after rare ones; positions 1 to 15: 0.354 against 0.308 [logq, last step; the probe batch is 8 contexts, so a few percent here is noise].
- (o) The count varies by 1130 neurons from token to token (standard deviation over probe tokens).

## 6. Surprises

- (o) Share of kept neurons inside own-count top-k 0.891 (width 0.2: 0.893); thresholds moved 0.263 of their start (0.258); they end between 0.822 and 1.66 (5th to 95th percentile).

## 7. Verdict

- **keep.** Test KL 0.2236 at 40,000 contexts: -12.8% against this seed's top-k with the correction (0.2565), -0.7% against width 0.2 (0.2252); final slopes -3.0% (this run) and -5.3% (top-k), both under-trained. The pass rule over three seeds, and the cut-off baseline of Amendment 2, are in the round log.

