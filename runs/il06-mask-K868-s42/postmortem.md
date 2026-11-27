# Postmortem: il06-mask-K868-s42

Sections 1 to 6 were written from `digest.md` and `scripts/logq.py` before this run's test KL was read. (o) is observed, (i) is inferred. "digest c" means section c of this run's digest; a logq citation gives the metric and step.

## 1. Health

- (o) Count 1.3% under K (856.5) [digest c]. No non-finite value, no spike window.
- (o) Not improving at the end: validation_kl changes by +0.52% over the last 10% of steps [digest c].
- (o) Validation 3.0% below training [digest c].

## 2. Timeline

- (o) Thresholds at 90% of their movement at step 2300; best probe KL at step 4800 [digest e].

## 3. Comparison

- (o) 1.44 at exactly K against the baseline's 0.557 [digest d].

## 4. Predictions

- Validation KL within 2% of the run of 26 Nov: **confirmed** (1.44 against 1.44).
- Share inside the top c of their token and layer: **0.539**, the lowest of the three shares: at 1% the mask is furthest from magnitude ranking [review table].
- Counts far from uniform: **confirmed** (16 to 73 a layer against 31).
- Thresholds keep moving past step 1000: **confirmed** (2300).

## 5. Where the gap comes from

- (o) By layer: layer 0 alone costs 0.171 nats [per-layer single_layer_kl, step 5000].

## 6. Surprises

- (o) Thresholds move by 1.33 times their starting size, the most of any run [review table].
- (o) Half-batch sign agreement of the threshold gradient 0.508 at the end [digest h].

## 7. Verdict

- **reference.** Test KL 1.4368, as on 26 Nov. Reference only.
