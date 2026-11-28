# Postmortem: il06-random-rcorr-K4312-s42

Sections 1 to 6 were written from `digest.md` and `scripts/logq.py` before this run's test KL was read. (o) is observed, (i) is inferred. "digest c" means section c of this run's digest; a logq citation gives the metric and step.

## 1. Health

- (o) Count exact (4312). No non-finite value, no spike window [digest c].
- (o) **Under-trained:** validation_kl falls by 1.39% over the last 10% of steps [digest c].
- (o) Validation 3.3% below training.
- (o) The run took twice the time of the others (1.04 s a step): the random draw is made on the CPU. It does not affect the result.

## 2. Timeline

- (o) Bypass share at 90% at step 2000, re-mixing matrix at 2700, bypass matrix at 2950: later than in the baseline (2150, 2250) [digest e].

## 3. Comparison

- (o) **1.45 nats at exactly K against the baseline's 0.309: 4.7 times higher**, and close to the correction with no neuron kept (1.56) [digest d; il06-none-rcorr-K0-s42].

## 4. Predictions

- B true, within 15% of the baseline: **refuted** (368% above).
- B false, close to the run with no neurons and far above the baseline: **confirmed** (1.45 against 1.56).
- output_share_from_kept_neurons far below the baseline's: **confirmed** (0.132 against 0.601) [logq output_share_from_kept_neurons, step 5000].

## 5. Where the gap comes from

- (o) 154 random neurons a layer are worth 7% over none (1.45 against 1.56), while the 154 largest are worth 80% (0.309). Which neurons are kept matters enormously; among sensible selections it matters by a few percent (i).

## 6. Surprises

- (o) No spike window here or in the run with no neurons, against 10 in the baseline: the spikes come with kept neurons that carry weight (i).

## 7. Verdict

- **discard.** Test KL at exactly K 1.440. A diagnostic, not a candidate: it refutes B from the other side. Nothing follows from it.
