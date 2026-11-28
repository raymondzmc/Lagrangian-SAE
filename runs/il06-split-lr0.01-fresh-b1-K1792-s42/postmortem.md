# Postmortem: il06-split-lr0.01-fresh-b1-K1792-s42

Sections 1 to 6 were written from `digest.md` and `scripts/logq.py` before this run's test KL was read. (o) is observed, (i) is inferred. "digest c" means section c of this run's digest; a logq citation gives the metric and step.

## 1. Health

- (o) Count exactly K at every token at inference (1,792, spread 0); in training the multiplier ends at 0.17 with the count at K.
- (o) No non-finite value; a few spike windows.
- (o) **Under-trained:** validation_kl falls by 5.2% over the last 20% of tokens.
- (o) Validation 1% below training.

## 2. Timeline

- (o) The 28 shifts reach 90% of their movement at step 1,150; the re-mixing matrix at 2,350 [review table].

## 3. Comparison

- (o) **0.4221 at exactly K: 1.9% below the baseline, not distinguishable from it; 10.9% above the old joint arm.**
- (o) On the probe batch it is ahead of the baseline in mid-training (0.554 against 0.611 at step 800 at rate 0.01) and level at the end (0.413 against 0.422).
- References at seed 42, 40,000 fresh contexts: baseline 0.4304 (final slope -3.7% over the last 20% of tokens), old joint arm 0.3807 (-4.9%), cut-off thresholds at rate 0.005 0.3581 (-5.3%). Noise line for one seed: 4.3%.

## 4. Predictions

- At step 0 it is the baseline: **confirmed** (probe KL 2.91, the baseline's).
- The split moves neurons from the early layers to layers 16 to 21 and 26: **confirmed** (19 to 179 a layer against 64).
- D2 carries the old joint arm's lead (within 4.3% of 0.3807): **refuted**.
- D2 is nearer the baseline than the joint arm: **confirmed**. The lead needs the count to vary by token, or the choice of neurons.
- The training count stays within 2% of K: **confirmed**.

## 5. Where the gap comes from

- (o) By token against the baseline: 0.378 against 0.369 after frequent tokens, 0.445 against 0.472 after rare ones (rate 0.01) [logq, step 5000]: a small gain after rare tokens, none after frequent ones.

## 6. Surprises

- (o) **A strong learned split of K across layers (19 to 179 a layer), with top-k's ranking and the same count at every token, changes the KL by under 2%.** The split is learned with a clear gradient (half-batch sign agreement 0.89); it just is not worth much at 64 a layer. This agrees with round 1's top-k under copied splits at 154 a layer (0.8% and 2.3%, inside the noise), and not with 30%, where a copied split was worth 17.9%.

## 7. Verdict

- **discard.** Test KL 0.4177: 2.5% below the baseline, not distinguishable; final slopes -5.2% and -3.7%, at matched tokens; all are under-trained (Amendment 1, C). Candidate D2 (the learned split alone, the same count at every token) is discarded at 64 a layer: the split is learned and is worth under 4.3%.
