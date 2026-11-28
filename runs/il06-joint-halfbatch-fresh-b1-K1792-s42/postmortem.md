# Postmortem: il06-joint-halfbatch-fresh-b1-K1792-s42

Round 4: confirmation of the change round 3 kept (thresholds measured in the layer's cut-off, rate 0.005), on part B's set-up at 40,000 fresh contexts. Sections 1 to 6 were written from the digest before this run's test KL was read. (o) observed, (i) inferred. Noise lines: 4.3% for one seed, 2.9% for three-seed means.

## 1. Health

- (o) Count -0.5% from K. No non-finite value; 6 spike windows.
- (o) **Under-trained:** -5.1% over the last 20% of tokens.
- (o) Validation 0.3% below training.

## 2. Timeline

- (o) Thresholds and re-mixing matrix reach 90% of their movement at the same steps as in the full-batch run (1,800 and 2,250 against 1,900 and 2,450) [review table].

## 3. Comparison

- (o) **0.3832 at exactly K against the full-batch run's 0.3807: +0.7%.** The data-order noise of this arm is 0.3% (B1).

## 4. Predictions

- Within 4.3% of the full-batch run, so the half batches do not matter: **confirmed** (+0.7%).
- More than 4.3% above it: **refuted**.
- The count ends within 1% of K: **confirmed**.

## 5. Where the gap comes from

- (o) No gap to locate.

## 6. Surprises

- (o) The selection is the full-batch run's in every diagnostic (share inside own-count top-k 0.722 against 0.725; thresholds moved 1.01 against 0.99).

## 7. Verdict

- **reference.** Test KL 0.3807 against the full-batch run's 0.3769 (+1.0%). Two half batches an update with the count's penalty on each half train the joint arm as one full batch does: Qwen3-1.7B's set-up carries no handicap from it.

