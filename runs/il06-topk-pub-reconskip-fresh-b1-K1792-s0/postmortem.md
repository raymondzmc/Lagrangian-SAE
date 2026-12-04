# Postmortem: il06-topk-pub-reconskip-fresh-b1-K1792-s0

Seed 0 (data order 0) of the published recipe in the form that did better on seed 42, at 64 a layer on
Qwen3-0.6B, against tuned top-k `il06-topk-rcorr-fresh-b1-lr0.0001-K1792-s0`. Sections 1 to 6 written before the test number
was read.

## 1. Health (observed, digest c)

- reached the count: yes (active_count 1792 against K 1792, +0.0%)
- NaN or spike: no (0 non-finite values, 0 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.64% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.419 against train_kl_window_mean 0.431 over the last 10% of steps (-2.6%)

## 2. Timeline

As seed 42's run of this form (digest e).

## 3. Comparison (observed, final.json; digest f)

Validation KL at K 0.4294 against tuned top-k's 0.4337 on this seed (-1.0%); seed 42: -0.6%.
Probe batch (step, validation KL, training KL): 2700: 0.458; end 0.420.

## 4. Predictions (hypothesis.md)

- the same reading as seed 42, within the one-seed noise line of its difference: **confirmed**
  (-1.0% against -0.6%).
- the same training shape as seed 42: see section 3 and digest f.

## 5. Where the gap comes from (inferred)

As in seed 42's postmortem: the fixed rate with no decay.

## 6. Surprises

None.

## 7. Verdict

Reference: a seed of step 4's comparison (three-seed table in the report). Test KL 0.4283 (tuned 0.4326).
