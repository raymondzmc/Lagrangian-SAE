# Postmortem: il06-joint-10k-K4312-s42

Sections 1 to 6 were written from `digest.md` and `scripts/logq.py` before this run's test KL was read. (o) is observed, (i) is inferred. "digest c" means section c of this run's digest; a logq citation gives the metric and step.

## 1. Health

- (o) Count 0.4% under K (4296). No non-finite value; 18 spike windows.
- (o) **Under-trained:** validation_kl falls by 3.80% over the last 10% of steps.
- (o) **Validation 7.8% above training** over the last 10% of steps (second pass).

## 2. Timeline

- (o) Thresholds at 90% of their movement at step 2,800, re-mixing matrix at 4,200: both at about the same share of training as in the 5,000-step run [digest e].

## 3. Comparison

- (o) **0.274 at exactly K against the 10,000-step baseline's 0.285: 3.8% lower.** At 5,000 steps the lead was 4.0% [digest d of both pairs].
- (o) Matched tokens along the two 10,000-step curves: 0.411 against 0.408 at step 2,700, 0.349 against 0.349 at 5,000, 0.289 against 0.301 at 7,500, 0.261 against 0.272 at 10,000 [probe validation_kl]. Level for the first half, about 4% ahead in the second.
- (o) Final slopes: -3.80% (this run) and -4.27% (its baseline).

## 4. Predictions

- More than 5% below the 5,000-step joint arm: **confirmed** (7.7%).
- Lead over the 10,000-step baseline wider or narrower than 4%: **neither**: 3.8%, unchanged. Length does not open the gap for this arm.
- Share inside own-count top-k above the 5,000-step run's 0.758: **confirmed, barely** (0.769). The drift towards magnitude ranking does not continue with length.

## 5. Where the gap comes from

- (o) By layer: a stronger split than at 5,000 steps (64 to 299 a layer against 84 to 271) [per-layer active_count].

## 6. Surprises

- (o) The old joint arm's lead is the same 4% at both lengths, so E (the ordering is set by where training stops) does not explain its smallness.
- (i) One seed. The provisional spread at 5% (three seeds of 26 Nov) is 1.4% of the baseline's KL, so a single-seed difference under about 4.3% is not distinguishable; B1's own measurement replaces this.

## 7. Verdict

- **reference.** Test KL 0.2700, 4.6% below the 10,000-step baseline (0.2830); at 5,000 steps the lead was 3.8% on test. Reference for B4: the old joint arm's lead does not change with length.
