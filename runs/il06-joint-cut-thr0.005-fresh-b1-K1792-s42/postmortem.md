# Postmortem: il06-joint-cut-thr0.005-fresh-b1-K1792-s42

Sections 1 to 6 were written from `digest.md` and `scripts/logq.py` before this run's test KL was read. (o) is observed, (i) is inferred. "digest c" means section c of this run's digest; a logq citation gives the metric and step.

## 1. Health

- (o) Count 0.9% under K at the end (1,776); the scale for exactly K is 0.995 [digest c, review table].
- (o) No non-finite value; 3 spike windows.
- (o) **Under-trained:** validation_kl falls by 5.3% over the last 20% of tokens (baseline 3.7%, old joint arm 4.9%).
- (o) Validation 2.6% below training (every context read once).

## 2. Timeline

- (o) Thresholds at 90% of their final movement at step 850, the re-mixing matrix at 2,200 [review table].
- (o) The multiplier ends at 0.013, against 0.087 in the old joint arm [logq multiplier, step 5000].

## 3. Comparison

- (o) **0.3581 at exactly K: 16.8% below the baseline (0.4304) and 5.9% below the old joint arm (0.3807), at matched tokens.** Both differences are above the 4.3% line.
- (o) Along the curve against the old joint arm: 0.636 against 0.733 at step 220, 0.545 against 0.536 at 800, 0.487 against 0.492 at 1,450, 0.413 against 0.432 at 2,700, 0.345 against 0.379 at 5,000 [probe validation_kl]. It starts far ahead (it starts as a magnitude cut-off), the old arm catches up by step 800, and this run pulls away over the second half.
- (o) Against the baseline: ahead at every point from step 220 (0.636 against 0.707) to the end (0.345 against 0.422).
- References at seed 42, 40,000 fresh contexts: baseline `il06-topk-rcorr-fresh-b1-lr0.0001-K1792-s42` 0.4304 (final slope -3.7% over the last 20% of tokens), old joint arm `il06-joint-fresh-b1-lr0.0001-K1792-s42` 0.3807 (-4.9%). Noise line for one seed: 4.3%.

## 4. Predictions

- At step 0, share inside own-count top-k 1.00 and a probe KL near the baseline's start: **confirmed** (3.08 against the baseline's 2.91 and the old joint arm's 5.43).
- F holds at 64, at least 4.3% below the old joint arm and more than 15% below the baseline: **confirmed on this seed** (5.9% and 16.8%).
- The lower rate is at least as good as the higher: **refuted**. At 0.002 the run is at 0.3755, 4.9% worse than at 0.005.

## 5. Where the gap comes from

- (o) By layer: 31 to 139 neurons a layer against 64, the old joint arm's split (26 to 147) a little milder.
- (o) By position against the old joint arm: 0.479 against 0.507 on positions 1 to 15, 0.323 against 0.365 on 16 to 63, 0.363 against 0.409 on 64 to 127, 0.329 against 0.354 after. By token: 0.323 against 0.351 after frequent tokens, 0.366 against 0.405 after rare ones [logq, step 5000]. Better everywhere, by 6% to 12%.

## 6. Surprises

- (o) The share of kept neurons inside own-count top-k ends at 0.863: the thresholds leave magnitude ranking for about one kept neuron in seven, where the old arm ends at 0.725 from the other side.
- (o) The count's spread over tokens is 398 around 1,792, about the old arm's (443): the count varying by token is common to both forms.

## 7. Verdict

- **keep.** Test KL at exactly K 0.3570 at 40,000 contexts: 16.6% below the baseline (0.4282) and 5.3% below the old joint arm (0.3769), at matched tokens; final slopes over the last 20% of tokens -5.3% (this run), -3.7% (baseline), -4.9% (old joint arm). All three are under-trained, so this is a verdict at 40,000 contexts only; B5 found the old arm's lead constant from 40,000 to 297,000 contexts. Mechanism: the selection starts at magnitude ranking and leaves it for one kept neuron in seven, with the count held within 1% of K. Kept, subject to confirmation: seeds 0 and 1 at 64 a layer, three seeds at 128, the rate 0.01 beside 0.005, then 32 and 256.
