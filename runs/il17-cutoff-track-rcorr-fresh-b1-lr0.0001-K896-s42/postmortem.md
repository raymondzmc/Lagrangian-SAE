# Postmortem: il17-cutoff-track-rcorr-fresh-b1-lr0.0001-K896-s42

Amendment 2's variable-count baseline, kept calibrated: an untrained magnitude cut-off per layer that moves 5% of the way to each batch's own cut-off, with the trained correction at 0.0001 (32 a layer, seed 42; Qwen3-1.7B, 20,000 fresh contexts). The count is K on average over tokens; nothing about the selection is trained. Sections 1 to 6 were written from the digest before the test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) The count holds: 871 neurons a token on the probe batch at the end (-2.8% from K); scale at scoring 1.004 [digest c, d].
- (o) No non-finite value; 15 spike windows.
- (o) **Under-trained:** validation_kl changes by -3.2% over the last 20% of tokens.
- (o) Validation 6.8% below training over the last 10% of steps.

## 2. Timeline

- (o) Only the correction trains; the cut-offs follow the activations.

## 3. Comparison

- (o) **0.6747 at K on average; -5.3% against top-k with the correction (0.7120)**; the frozen form (0.6305) is -6.5% against this run, at matched tokens.

## 4. Predictions

- The scale at scoring within 3% of 1: **confirmed** (1.004).
- Below top-k with the correction: **confirmed** (-5.3%).
- Above the frozen form: **confirmed** (the frozen form is -6.5%).

## 5. Where the gap comes from

- (o) The count varies by 199 neurons from token to token (standard deviation over probe tokens); inside a layer the largest magnitudes are kept.

## 6. Surprises

- (o) On Qwen3-1.7B keeping the cut-off calibrated matters (no as-built run at this setting against the as-built run).

## 7. Verdict

- **baseline.** Test KL 0.6715 at K on average: -5.2% against top-k with the correction (0.7084); the frozen form (0.6288) is -6.4% against this run; slopes -3.2% (this run) and -4.6% (top-k), under-trained. The variable-count baseline at this setting.
