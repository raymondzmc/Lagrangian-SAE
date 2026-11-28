# Postmortem: il06-topk-rcorr-acc4-lr0.001-K1792-s42

Part B4 of Amendment 1: a point of a learning curve. Sections 1 to 6 were written from the digest and `scripts/logq.py` before this run's test KL was read. (o) observed, (i) inferred. Noise: a single-seed difference under 4.3% is not distinguishable (B1).

## 1. Health

- (o) Count exact. No non-finite value; 0 spike windows.
- (o) Final slope -9.0% over the last 20% of tokens.
- (o) Validation 4.1% below training.

## 2. Timeline

- (o) 1,250 updates of 32 contexts on the old 40,000 contexts, as the rest of B3.

## 3. Comparison

- (o) **0.5247 at exactly K: +16.9% against the same batch at 3e-4 (0.4489) and +20.8% against 8 contexts an update at 1e-4 (0.4345).**

## 4. Predictions

- Worse than 3e-4: **confirmed**.
- More than 4.3% below 0.4345, so the larger batch would be the better level: **refuted**.

## 5. Where the gap comes from

- (o) Not looked at: the run only closes the grid.

## 6. Surprises

- (o) None: 3e-4 is the larger batch's best rate, inside the extended grid.

## 7. Verdict

- **reference.** Test KL 0.5218. B3 is closed: 8 contexts an update stands (0.4345 against the larger batch's best of 0.4489).

