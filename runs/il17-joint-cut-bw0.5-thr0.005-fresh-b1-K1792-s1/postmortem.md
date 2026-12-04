# Postmortem: il17-joint-cut-bw0.5-thr0.005-fresh-b1-K1792-s1

The method with the correction at 1e-4 (the brief's frozen rate) on Qwen3-1.7B at 64 a layer, seed 1 (data order 1),
trained to be probed beside seed 42's repeat. Sections 1 to 6 written before the test number was read.

## 1. Health (observed, digest c)

- reached the count: no (active_count 1699 against K 1792, -5.2%)
- NaN or spike: yes (0 non-finite values, 24 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -5.83% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.519 against train_kl_window_mean 0.518 over the last 10% of steps (+0.1%)

The count is held from above (the one-sided multiplier) and sits 5% under K on the probe batch at the end; scoring
solves the common scale to exactly K. Many spike windows (as on seed 42's run at this rate): the correction at 1e-4 is
less steady on this model than at 3e-5, which is why 3e-5 was chosen on validation. Under-trained.

## 2. Timeline

As seed 42's run at this rate (digest e).

## 3. Comparison (observed, final.json and probing.json)

Test KL 0.5046, against 0.4635 for the method at 3e-5 and 0.5672 for top-k on this seed.
Probing (k = 1, 5, 16): 0.6626, 0.7490, 0.8075; the 3e-5 method 0.6465, 0.7379, 0.8014;
top-k 0.6570, 0.7487, 0.8065.

## 4. Predictions (hypothesis.md)

- test KL above the 3e-5 method's and below top-k's: **confirmed** (0.5046 between 0.4635 and 0.5672).
- probing at k = 5 above top-k's and above the 3e-5 method's: **confirmed**
  (+0.0003 against top-k, +0.0110 against the 3e-5 method).

## 5. Where the gap comes from (inferred)

As on seed 42: with the faster correction the method's KL is higher and its kept neurons probe better. The probing
lead over the 3e-5 method holds on every seed; the lead over top-k at k = 5 is small on this seed.

## 6. Surprises

None beyond seed 42's.

## 7. Verdict

Reference: with seeds 42, 0 and 1, the method at 1e-4 probes above the 3e-5 method in every seed at every k, and above
top-k in every seed at k = 1 and 5 (level at k = 16; level against the cut-off at k = 5 and 16).
