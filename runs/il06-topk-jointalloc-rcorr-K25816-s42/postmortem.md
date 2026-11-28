# Postmortem: il06-topk-jointalloc-rcorr-K25816-s42

Sections 1 to 6 were written from `digest.md` and `scripts/logq.py` before this run's test KL was read. (o) is observed, (i) is inferred. "digest c" means section c of this run's digest; a logq citation gives the metric and step.

## 1. Health

- (o) Count exact (25816). No non-finite value; 5 spike windows.
- (o) **Under-trained:** validation_kl falls by 2.6% over the last 10% of steps; the uniform 30% baseline had stopped improving (+0.8%).

## 2. Timeline

- (o) Re-mixing matrix at 90% of its final change at step 2,150, as in the uniform baseline [digest e].

## 3. Comparison

- (o) **0.0718 at exactly K against the uniform baseline's 0.0875: 17.9% lower. The joint run is at 0.0632**, 12.0% below this run [digest d].

## 4. Predictions

- H true, within 5% of the joint run: **refuted** (13.6% above it).
- H false, nearer the uniform baseline: **refuted** too. It sits between: the split gives 0.0157 of the joint arm's lead of 0.0243, about two thirds.
- single_layer_kl falls in the layers given more neurons: not checked layer by layer; the sum over layers is 0.103 against 0.140 for the uniform baseline.

## 5. Where the gap comes from

- (o) By layer: 404 to 1,350 a layer against a uniform 922 [per-layer active_count]. By position: 0.143 on positions 1 to 15, 0.066 to 0.070 after.

## 6. Surprises

- (o) At 30% a fixed split of K across layers, given to plain top-k, beats the uniform baseline by more than the 15% the pass rule asks for, on this seed. At 5% the same idea gave 2.3%. The split matters where many neurons are kept.
- (i) One seed. The provisional spread at 5% (three seeds of 26 Nov) is 1.4% of the baseline's KL, so a single-seed difference under about 4.3% is not distinguishable; B1's own measurement replaces this.

## 7. Verdict

- **inconclusive.** Test KL 0.0719, 17.5% below the uniform 30% baseline (0.0871); the joint run is at 0.0636. One seed, and this run is still improving where its baseline is not. It supports candidate D2 at high counts: the split of K across layers is worth about two thirds of the joint arm's lead at 30%.
