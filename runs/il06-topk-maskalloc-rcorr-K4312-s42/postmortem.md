# Postmortem: il06-topk-maskalloc-rcorr-K4312-s42

Sections 1 to 6 were written from `digest.md` and `scripts/logq.py` before this run's test KL was read. (o) is observed, (i) is inferred. "digest c" means section c of this run's digest; a logq citation gives the metric and step.

## 1. Health

- (o) Count exact. No non-finite value; spike windows as in the baseline.
- (o) **Under-trained:** validation_kl still falling over the last 10% of steps [digest c].
- (o) Validation below training [digest c].

## 2. Timeline

- (o) Re-mixing and bypass matrices at 90% at steps 2000 to 2050, as in the baseline [digest e].

## 3. Comparison

- (o) 0.312 at exactly K against the uniform baseline's 0.309: **0.8% higher** [digest d].
- (o) Probe KL 0.448 at step 1450 (baseline 0.435) and 0.301 at the end (baseline 0.294) [probe validation_kl of both runs].

## 4. Predictions

- C, at or below the joint run's and below the baseline's: **refuted** (0.312; joint 0.297, baseline 0.309).
- C false, within 3% of the baseline: **confirmed**. The split the mask learns with no correction is worth nothing once the correction is trained.
- Above the baseline, so the learned split is worse than uniform: by 0.8%, inside what one seed can show.

## 5. Where the gap comes from

- (o) By layer: counts 92 to 277 against a uniform 154; the layers given fewer neurons (1 to 9) cost more when read alone [per-layer active_count and single_layer_kl, step 5000].

## 6. Surprises

- (o) Under a correction the split of K across layers barely matters at 5%: three different splits (uniform, the mask-alone run's, the joint run's) end within 3% of each other.

## 7. Verdict

- **discard.** Test KL 0.3091, 0.7% above the uniform baseline. The mask-alone run's split of K across layers is not worth copying under a correction.
