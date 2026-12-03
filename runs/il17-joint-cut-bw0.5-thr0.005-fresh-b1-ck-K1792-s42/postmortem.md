# Postmortem: il17-joint-cut-bw0.5-thr0.005-fresh-b1-ck-K1792-s42

An exact repeat of `il17-joint-cut-bw0.5-thr0.005-fresh-b1-K1792-s42` (the method with the correction at 1e-4, the
brief's frozen rate, on Qwen3-1.7B at 64 a layer, seed 42), run so that its weights are kept and it can be probed
(fixed-KL task, step 5).

## 1. Health (observed, digest c)


- reached the count: no (active_count 1697 against K 1792, -5.3%)
- NaN or spike: yes (0 non-finite values, 17 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by -0.75% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.455 against train_kl_window_mean 0.504 over the last 10% of steps (-9.7%)

## 2. Timeline

As the first run's.

## 3. Comparison with the first run (observed, final.json of both)

Test KL 0.4917674340 in both: identical.

## 4. Predictions (hypothesis.md)

- test KL reproduces the first run's: **confirmed**.
- sparse probing at k = 5 within 0.008 of top-k's seed-42 value (0.7433), not behind: **confirmed, and above it**:
  0.7506 (+0.0073). At k = 1 0.6716 against 0.6547 (+0.0169); at k = 16 0.8102 against 0.8074 (+0.0028).

## 5. Where the gap comes from (inferred)

The method with the correction at 3e-5 (the rate chosen on validation KL for Qwen3-1.7B) probes 0.7303 at k = 5 on
seed 42; at 1e-4 it probes 0.7506. The probing deficit reported at 64 a layer on Qwen3-1.7B goes with the slower
correction, not with the mask: at 1e-4 the correction does more of the work (its KL is 4.5% higher, 0.4918 against
0.4707 three-seed) and the kept neurons stay closer to their own activations. One seed: an indication.

## 6. Surprises

The arm with the higher KL probes better. Probing and KL do not rank the two rates of the correction the same way.

## 7. Verdict

Reference. Reported beside the probing table; seeds 0 and 1 of this arm would make it a reading (not run: the brief
asks for seed 42).
