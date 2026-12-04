# Postmortem: il06-topk-pub-reconskip-fresh-b1-K3584-s1

Seed 1 (data order 1) of the published recipe in the form that did better on seed 42, at 128 a layer on
Qwen3-0.6B, against tuned top-k `il06-topk-rcorr-fresh-b1-lr0.0001-K3584-s1`. Sections 1 to 6 written before the test number
was read.

## 1. Health (observed, digest c)

- reached the count: yes (active_count 3584 against K 3584, +0.0%)
- NaN or spike: yes (0 non-finite values, 2 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -3.47% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.343 against train_kl_window_mean 0.341 over the last 10% of steps (+0.7%)

## 2. Timeline

As seed 42's run of this form (digest e).

## 3. Comparison (observed, final.json; digest f)

Validation KL at K 0.3415 against tuned top-k's 0.3302 on this seed (+3.4%); seed 42: +1.9%.
Probe batch (step, validation KL, training KL): 2700: 0.368; end 0.338.

## 4. Predictions (hypothesis.md)

- the same reading as seed 42, within the one-seed noise line of its difference: **confirmed**
  (+3.4% against +1.9%).
- the same training shape as seed 42: see section 3 and digest f.

## 5. Where the gap comes from (inferred)

As in seed 42's postmortem: the fixed rate with no decay.

## 6. Surprises

None.

## 7. Verdict

Reference: a seed of step 4's comparison (three-seed table in the report). Test KL 0.3397 (tuned 0.3287).
