# Postmortem: il06-mask-K25816-s42

Sections 1 to 6 were written from `digest.md` and `scripts/logq.py` before this run's test KL was read. (o) is observed, (i) is inferred. "digest c" means section c of this run's digest; a logq citation gives the metric and step.

## 1. Health

- (o) Count 0.6% under K (25674), within 1% from step 130 [digest c, e]. No non-finite value; 1 spike window.
- (o) **Under-trained:** validation_kl falls by 1.84% over the last 10% of steps [digest c].
- (o) Validation 4.7% below training.

## 2. Timeline

- (o) Thresholds at 90% of their movement at step 1950; best probe KL at step 4800 [digest e].

## 3. Comparison

- (o) 0.0793 at exactly K, **9.5% below the baseline** with no correction at all [digest d].

## 4. Predictions

- Validation KL within 2% of the run of 26 Nov: **confirmed** (0.0793 against 0.0791).
- Share inside the top c of their token and layer: **0.886**. Near the 0.9 line: at 30% the mask ranks almost as top-k does, and what differs is how many it keeps where [review table].
- Counts far from uniform: **confirmed** (399 to 1350 a layer against 922).

## 5. Where the gap comes from

- (o) By layer: the single-layer KLs sum to 0.088, about the whole-model KL (0.076): with no correction the layers add up [per-layer single_layer_kl, step 5000].

## 6. Surprises

- (o) The count's spread over tokens is 2490 around 25816.

## 7. Verdict

- **reference.** Test KL 0.0793, as on 26 Nov: 9.0% below the 30% baseline with 86,016 trained numbers against 58.7M. Reference only.
