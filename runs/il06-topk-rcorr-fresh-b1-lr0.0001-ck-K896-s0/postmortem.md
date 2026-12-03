# Postmortem: il06-topk-rcorr-fresh-b1-lr0.0001-ck-K896-s0

An exact repeat of `il06-topk-rcorr-fresh-b1-lr0.0001-K896-s0`, run on 3 Dec so that its weights are kept for the fixed-KL task's behaviour measures.

## 1. Health (observed, digest section c)

- reached the count: yes (active_count 896.0 against K 896.0, +0.0%)
- NaN or spike: yes (0 non-finite values, 3 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.27% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.539 against train_kl_window_mean 0.550 over the last 10% of steps (-2.0%)

Under-trained, as every arm (validation KL still falling over the last 10% of steps).

## 2. Timeline

As the first run's: nothing in the arm draws random numbers once the data order is fixed.

## 3. Comparison with the first run (observed, final.json of both)

Validation KL at K: 0.5489499483 here, 0.5489499483 first; test KL 0.5467648659 against 0.5467648659. Identical.

## 4. Predictions

- test KL reproduces the first run's to every stored digit: **confirmed**.

## 5. Where the gap comes from

No gap.

## 6. Surprises

None. Its behaviour measures (behaviour.json, commit 4954fb7): test-row KL 0.5468, ARC-Easy agreement 0.641.

## 7. Verdict

Reference (a repeat): its weights stand for the first run in the behaviour tables.
