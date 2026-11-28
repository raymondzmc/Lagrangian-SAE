# Postmortem: il06-joint-cut-lr0.005-K4312-s42

Sections 1 to 6 were written from `digest.md` and `scripts/logq.py` before this run's test KL was read. (o) is observed, (i) is inferred. "digest c" means section c of this run's digest; a logq citation gives the metric and step.

## 1. Health

- (o) Count 0.6% under K (4284), within 1% of K only from the last step [digest c, e].
- (o) No non-finite value; 9 spike windows.
- (o) By the rule not improving at the end (-0.95% over the last 10% of steps, the line is -1%): borderline, treated as **under-trained** [digest c].
- (o) Validation 3.8% below training over the last 10% of steps.

## 2. Timeline

- (o) Thresholds at 90% of their final movement at step 900, re-mixing matrix at 2,050, bypass matrix at 2,100 [digest e].
- (o) The multiplier peaks near 1.7 at step 120 and falls to 0.03 [digest f].

## 3. Comparison

- (o) **0.269 at exactly K against the baseline's 0.309: 13.0% lower; against the joint arm's 0.297: 9.4% lower** [digest d].
- (o) Ahead of the baseline at matched steps along the curve: probe KL 0.428 against 0.462 at step 220, 0.381 against 0.435 at 1,450, 0.316 against 0.375 at 2,700, 0.260 against 0.294 at 5,000 [digest f of both]. The curves separate in the first few hundred steps and do not meet again.
- (o) Final slopes: this run -0.95%, the baseline -2.51%. The baseline is closing at the end, so the lead at a longer length may be smaller (i).
- Baseline `il06-topk-rcorr-K4312-s42`: 0.309 at exactly K; probe KL 0.435, 0.375, 0.294 at steps 1,450, 2,700, 5,000; final slope -2.5% over the last 10% of steps.

## 4. Predictions

- At step 0, share inside own-count top-k 1.00 and KL near the baseline's 1.64: **confirmed** (1.75; overlap with uniform top-k 0.76 because the count varies by token and layer).
- F true, below the joint arm and at least 5% below the baseline: **confirmed on this seed** (13.0%).
- Share inside own-count top-k still above 0.9 at the end: **refuted, narrowly** (0.887). The thresholds leave magnitude ranking a little, far less than the old joint arm (0.758).
- Reaches the count within 1%: **confirmed**.

## 5. Where the gap comes from

- (o) By layer: counts 100 to 239 against a uniform 154, fewer in layers 1 to 11, more in 16 to 21 and 26: the joint arm's split in a milder form (it had 84 to 271) [per-layer active_count, step 5000].
- (o) By position: better than the baseline everywhere, most on positions 1 to 15 (0.356 against 0.422) and 64 to 127 (0.260 against 0.305) [logq validation_kl_position_*, step 5000].
- (o) By token: 0.242 against 0.260 after frequent tokens, 0.276 against 0.325 after rare ones: the gain is larger after rare tokens.

## 6. Surprises

- (o) The lower threshold rate (0.005) is better than 0.02 (0.269 against 0.277) and moves the thresholds half as far (0.25 against 0.44 of their starting size): from this start, less movement is better.
- (o) The count's spread over tokens is 756 around 4312, as large as the old joint arm's: the count varying by token comes with the cut-off, not with training.
- (i) One seed. The provisional spread at 5% (three seeds of 26 Nov) is 1.4% of the baseline's KL, so a single-seed difference under about 4.3% is not distinguishable; B1's own measurement replaces this.

## 7. Verdict

- **inconclusive.** Test KL at exactly K 0.2665, 13.2% below the baseline's 0.3070 at matched tokens (final slopes -0.95% and -2.51%). The best run of the loop so far. No verdict on the method is taken from it under Amendment 1 (C): it is one seed, at the old 5% setting, and the baseline is still improving faster than it at the end. Carried forward: thresholds in the layer's cut-off at the low rate, to be run at 64 a layer once part B has fixed the set-up.
