# Postmortem: il06-topk-rcorr-K868-s42

Sections 1 to 6 were written from `digest.md` and `scripts/logq.py` before this run's test KL was read. (o) is observed, (i) is inferred. "digest c" means section c of this run's digest; a logq citation gives the metric and step.

## 1. Health

- (o) Count exact (868) [digest c]. No non-finite value; 1 spike window.
- (o) **Under-trained:** validation_kl falls by 1.49% over the last 10% of steps [digest c].
- (o) Validation 2.3% below training [digest c].

## 2. Timeline

- (o) Bypass share at 90% at step 2400, re-mixing matrix at 2550, bypass matrix at 2600: later than at 5% [digest e].
- (o) Probe KL 0.732 at step 1450, 0.636 at 2700, 0.547 at 5000; best at step 4850 [summary table in the round log, digest e].

## 3. Comparison

- (o) 0.557 at exactly K; the mask alone is at 1.44, 159% above [digest d].

## 4. Predictions

- Validation KL within 2% of the run of 26 Nov: **confirmed** (0.557 against 0.557).
- Correction at 90% before step 2500: **refuted**, narrowly (2550 and 2600).
- Bypass share higher at 1% than at 30%: **confirmed** (mean over layers 0.181 against 0.033).
- Still improving at the end: no. **Refuted** (1.49%).

## 5. Where the gap comes from

- (o) By layer: layer 1 alone costs 0.153 nats, the most; the single-layer KLs sum to 1.57 [per-layer single_layer_kl, step 5000].
- (o) Out of context a replaced layer reproduces little of the original MLP's output: single-layer FVU 0.57 on average.

## 6. Surprises

- (o) The re-mixing matrix moves further than at 5%: norm of (R - I) 19.3 over all layers [review table].

## 7. Verdict

- **baseline.** Test KL at exactly K 0.5564, the run of 26 Nov to four figures (0.5564): the probe does not change a run at full size. It is the 1% baseline of this loop at 5,000 steps. Next: it is still improving, so any longer comparison must lengthen it too.
