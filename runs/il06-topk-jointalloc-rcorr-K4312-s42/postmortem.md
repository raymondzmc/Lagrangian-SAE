# Postmortem: il06-topk-jointalloc-rcorr-K4312-s42

Sections 1 to 6 were written from `digest.md` and `scripts/logq.py` before this run's test KL was read. (o) is observed, (i) is inferred. "digest c" means section c of this run's digest; a logq citation gives the metric and step.

## 1. Health

- (o) Count exact. No non-finite value; spike windows as in the baseline.
- (o) **Under-trained:** validation_kl still falling over the last 10% of steps [digest c].
- (o) Validation below training [digest c].

## 2. Timeline

- (o) Re-mixing and bypass matrices at 90% at steps 2000 to 2050, as in the baseline [digest e].

## 3. Comparison

- (o) 0.302 at exactly K against the uniform baseline's 0.309: **2.3% lower** [digest d].
- (o) Probe KL 0.470 at step 1450 (baseline 0.435) and 0.289 at the end (baseline 0.294) [probe validation_kl of both runs].

## 4. Predictions

- C, at or below the joint run's and below the baseline's: **refuted** for the first (0.302 against 0.297), confirmed for the second (2.3% below).
- C false, within 3% of the baseline: **confirmed**. The joint run's split across layers accounts for about half of its 4.0% lead; the rest, its choice of neurons inside a layer and its count that varies by token, is worth about 1.7%.

## 5. Where the gap comes from

- (o) By layer: counts 81 to 271 against a uniform 154; the layers given fewer neurons (1 to 9) cost more when read alone [per-layer active_count and single_layer_kl, step 5000].

## 6. Surprises

- (o) Under a correction the split of K across layers barely matters at 5%: three different splits (uniform, the mask-alone run's, the joint run's) end within 3% of each other.

## 7. Verdict

- **discard.** Test KL 0.3005, 2.1% below the uniform baseline and 1.8% above the joint run. Not kept as a method: far from 15%. It shows the joint run's lead at 5% is about half its split across layers. Next: let the split and the ranking be learned from a start at magnitude ranking (round 2).
