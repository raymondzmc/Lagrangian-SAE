# Postmortem: il06-joint-layerthr-K4312-s42

Sections 1 to 6 were written from `digest.md` and `scripts/logq.py` before this run's test KL was read. (o) is observed, (i) is inferred. "digest c" means section c of this run's digest; a logq citation gives the metric and step.

## 1. Health

- (o) Count 1.2% under K (4262), never within 1% [digest c, e]. No non-finite value; 13 spike windows.
- (o) **Under-trained:** validation_kl falls by 1.64% over the last 10% of steps.
- (o) Validation 0.9% below training.

## 2. Timeline

- (o) The 28 thresholds reach 90% of their movement at step 340, long before the correction (1,950) [digest e]. The split across layers is settled in the first tenth of training (i).

## 3. Comparison

- (o) **0.281 at exactly K: 9.0% below the baseline, 5.4% below the joint arm, with 28 trained selection numbers** against 86,016 [digest d].
- (o) Against top-k under the joint run's split with the count exact at every token (`il06-topk-jointalloc-rcorr-K4312-s42`, 0.302): 7.0% lower. The two differ in the split (this run's is its own) and in the count varying by token.
- (o) Probe KL 0.437 at step 1,450 (baseline 0.435), 0.348 at 2,700 (0.375), 0.280 at 5,000 (0.294): level until mid-training, ahead after. Final slopes -1.64% and -2.51%.
- Baseline `il06-topk-rcorr-K4312-s42`: 0.309 at exactly K; probe KL 0.435, 0.375, 0.294 at steps 1,450, 2,700, 5,000; final slope -2.5% over the last 10% of steps.

## 4. Predictions

- Share inside own-count top-k 1.00 throughout: **confirmed**.
- F true, at or below the joint arm with 28 numbers: **confirmed on this seed**.
- Above `il06-topk-jointalloc-rcorr` would mean a varying count costs: **refuted**; it is below it.
- Its split resembles the joint run's: **confirmed**, and stronger (56 to 294 a layer against 84 to 271; layers 1 to 4 get 56 to 63).

## 5. Where the gap comes from

- (o) By layer: layers 1 to 8 keep 56 to 86 neurons, layers 16 to 21 and 26 keep 193 to 294 [per-layer active_count, step 5000].
- (o) By position: 0.397 on positions 1 to 15 (baseline 0.422), 0.268 to 0.277 after. By token: 0.261 frequent, 0.298 rare [logq, step 5000].

## 6. Surprises

- (o) The thresholds' gradient agrees between the two halves of the probe batch 71% of the time here, against 50% for per-neuron thresholds: one number a layer averages thousands of neurons' noise away.
- (o) With magnitude ranking forced and only the split and the varying count learned, the arm is better than the per-neuron thresholds of round 1. So what the old joint arm added inside a layer was not helping.
- (i) One seed. The provisional spread at 5% (three seeds of 26 Nov) is 1.4% of the baseline's KL, so a single-seed difference under about 4.3% is not distinguishable; B1's own measurement replaces this.

## 7. Verdict

- **inconclusive.** Test KL 0.2799, 8.8% below the baseline with 28 trained selection numbers (final slopes -1.64% and -2.51%). No verdict on the method is taken from it under Amendment 1 (C): it is one seed, at the old 5% setting, and both arms are under-trained. Carried forward as the form of candidate D2 (the learned split alone) that lets the count vary by token.
