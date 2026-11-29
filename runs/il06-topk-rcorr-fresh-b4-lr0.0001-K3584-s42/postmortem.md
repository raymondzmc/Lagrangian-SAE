# Postmortem: il06-topk-rcorr-fresh-b4-lr0.0001-K3584-s42

Amendment 2, F: top-k with the trained correction at 160,000 fresh contexts, 128 a layer, seed 42, Qwen3-0.6B. Mask arms keep K a token on average over tokens. Sections 1 to 6 were written from the digest before the test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) Count exact from K at the end; no non-finite value; 21 of 439 windows hold a spike [digest c].
- (o) **Under-trained:** validation_kl still changes by -1.5% over the last 10% of steps.
- (o) Validation 1.5% below training.

## 2. Timeline

- (o) See digest e.

## 3. Comparison

- (o) **0.2729 at exactly K**, -18.3% against its 40,000-context run (0.3339).

## 4. Predictions

- About 18% below its 40,000-context value: **confirmed** (-18.3%).
- Still improving at the end: **confirmed**.

## 5. Where the gap comes from

- (o) Not broken down further; the three arms' digests share their per-layer tables.

## 6. Surprises

- (o) With four times the text the cut-off baseline's lead over top-k shrinks (-8.1% at 40,000 contexts, -4.5% at 160,000) while the method's lead over the cut-off baseline grows (-7.5% to -9.8%). (i) A varying count helps most early; the trained thresholds keep paying.

## 7. Verdict

- **baseline.** Test KL 0.2698. The matched-token baseline at 128 a layer.
