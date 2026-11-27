# Postmortem: il06-topk-rcorr-K25816-s42

Sections 1 to 6 were written from `digest.md` and `scripts/logq.py` before this run's test KL was read. (o) is observed, (i) is inferred. "digest c" means section c of this run's digest; a logq citation gives the metric and step.

## 1. Health

- (o) Count exact (25816). No non-finite value; 2 spike windows.
- (o) **Not improving at the end**, and the probe KL is worse at the end (0.0924) than at its best (0.0892, step 4250); validation_kl changes by +0.80% over the last 10% of steps [digest c, e].
- (o) Validation 5.7% **above** training over the last 10% of steps (0.0924 against 0.0874): the only run of the round with that sign [digest c].

## 2. Timeline

- (o) The correction's update-to-weight ratio is under 1e-4 from step 1250 (rate 1e-5); the re-mixing matrix is at 90% of its final change at step 2150 [digest e].

## 3. Comparison

- (o) 0.0875 at exactly K. The mask alone is at 0.0793, 9.5% **below** this baseline: at 30% the correction no longer makes up for the selection [digest d].

## 4. Predictions

- Validation KL within 2% of the run of 26 Nov: **confirmed** (0.0875 against 0.087).
- Correction at 90% before step 2500: **confirmed**.
- Still improving at the end: no. **Confirmed** here, alone among the baselines.

## 5. Where the gap comes from

- (o) By layer: layer 0 alone costs 0.0160 nats, 6.2 times the median layer [digest h].

## 6. Surprises

- (o) The correction barely moves: norm of (R - I) 2.14 over all layers against 17.6 at 5%, at a rate ten times lower [review table]. Whether a higher rate would let it do more is a tuning question for the baseline; the report of 26 Nov found 1e-4 worse (0.147).

## 7. Verdict

- **baseline.** Test KL at exactly K 0.0871, as on 26 Nov (0.0871). It is the 30% baseline. It is the one baseline that has stopped improving, and its validation KL is above its training KL.
