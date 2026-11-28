# Postmortem: il06-joint-thr0.03-K4312-s42

Sections 1 to 6 were written from `digest.md` and `scripts/logq.py` before this run's test KL was read. (o) is observed, (i) is inferred. "digest c" means section c of this run's digest; a logq citation gives the metric and step.

## 1. Health

- (o) Count 0.2% under K (4304), within 1% from step 4,100 [digest c, e]. No non-finite value.
- (o) **Under-trained:** validation_kl falls by 2.07% over the last 10% of steps.
- (o) Validation below training.

## 2. Timeline

- (o) Thresholds at 90% of their movement before the re-mixing matrix, as in the joint arm at 0.1 [digest e].

## 3. Comparison

- (o) **0.284 at exactly K: 8.3% below the baseline; the joint arm at rate 0.1 is at 0.297** [digest d].
- (o) Final slopes: this run -2.07%, the joint arm at 0.1 -2.51%, the baseline -2.51%.
- Baseline `il06-topk-rcorr-K4312-s42`: 0.309 at exactly K; probe KL 0.435, 0.375, 0.294 at steps 1,450, 2,700, 5,000; final slope -2.5% over the last 10% of steps.

## 4. Predictions

- G true, at least 5% below the joint arm at 0.1: **not met** (4.4% below 0.297).
- G false, within 2%: **not met either**. Between the two lines: a lower threshold rate helps by 3% to 4%, which one seed cannot separate from the provisional noise.
- Thresholds move less than at 0.1 (1.08): **confirmed** (0.655); reaches the count: **confirmed**.

## 5. Where the gap comes from

- (o) By layer: counts 95 to 267 (rate 0.03) and 100 to 264 (rate 0.01), a milder split than at rate 0.1 (84 to 271). By position and token the profile is the joint arm's [logq, step 5000].

## 6. Surprises

- (o) Share inside own-count top-k: 0.785 at rate 0.03 and 0.727 at 0.01, against 0.758 at 0.1: the lower rate does not bring the mask nearer magnitude ranking; it only moves it less from where it started.
- (i) One seed. The provisional spread at 5% (three seeds of 26 Nov) is 1.4% of the baseline's KL, so a single-seed difference under about 4.3% is not distinguishable; B1's own measurement replaces this.

## 7. Verdict

- **inconclusive.** Test KL 0.2808, 8.5% below the baseline and 4.9% below the joint arm at rate 0.1 (0.2952). No verdict on the method is taken from it under Amendment 1 (C): it is one seed, at the old 5% setting, and the 4% to 5% over the old joint arm is at the edge of the provisional noise. If the per-neuron arm is used again, its threshold rate is 0.03, not 0.1.
