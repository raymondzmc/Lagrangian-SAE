# Postmortem: il17-topk-pub-recon-fresh-b1-K3584-s0

Seed 0 (data order 0) of the published recipe in the form that did better on seed 42, at 128 a layer on
Qwen3-1.7B, against tuned top-k `il17-topk-rcorr-fresh-b1-lr3e-05-order0-K3584-s42`. Sections 1 to 6 written before the test number
was read.

## 1. Health (observed, digest c)

- reached the count: yes (active_count 3584 against K 3584, +0.0%)
- NaN or spike: yes (0 non-finite values, 1 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -2.44% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.434 against train_kl_window_mean 0.451 over the last 10% of steps (-3.9%)

## 2. Timeline

As seed 42's run of this form (digest e).

## 3. Comparison (observed, final.json; digest f)

Validation KL at K 0.4528 against tuned top-k's 0.4209 on this seed (+7.6%); seed 42: +11.7%.
Probe batch (step, validation KL, training KL): 2700: 0.445; end 0.419.

## 4. Predictions (hypothesis.md)

- the same reading as seed 42, within the one-seed noise line of its difference: **confirmed** (Qwen3-1.7B's one-seed line, 14%)
  (+7.6% against +11.7%).
- the same training shape as seed 42: see section 3 and digest f.

## 5. Where the gap comes from (inferred)

As in seed 42's postmortem: the fixed rate with no decay.

## 6. Surprises

None.

## 7. Verdict

Reference: a seed of step 4's comparison (three-seed table in the report). Test KL 0.4529 (tuned 0.4168).
