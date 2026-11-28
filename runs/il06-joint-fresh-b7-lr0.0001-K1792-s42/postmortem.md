# Postmortem: il06-joint-fresh-b7-lr0.0001-K1792-s42

Part B4 of Amendment 1, the last leg: every context of the fresh pool read once (297,000 contexts, 75.7M tokens, 7.4 times the old budget). Sections 1 to 6 were written from the digest before this run's test KL was read. (o) observed, (i) inferred. Noise line for one seed: 4.3%.

## 1. Health

- (o) Count -0.7% from K. No non-finite value; 15 spike windows.
- (o) **Under-trained** by the amendment's rule: validation_kl still changes by -6.3% over the last 20% of tokens, at 7.4 times the old budget.
- (o) Validation 2.4% below training over the last 10% of steps (every context read once).

## 2. Timeline

- (o) Re-mixing matrix at 90% of its final change at step 15300 of 37125 [digest e].

## 3. Comparison

- (o) **0.2888 at exactly K** at rate 0.0001; the other rate gives 0.2856.
- (o) Against the same rate at 160,000 contexts (0.3125): -7.6%.
- (o) **Against the baseline at the same rate (0.3214): -10.2%** at matched tokens; final slopes -6.3% (this run) and -5.7% (baseline). Each arm at its best rate: 0.2856 against 0.3214, 11.2% lower.

## 4. Predictions

- Lower than at 4 times the tokens: **confirmed** (-7.6%).
- Converged by the rule: **no** (-6.3% over the last 20% of tokens).
- Lead between 9% and 16% again: **confirmed** (-10.2%). Under 4.3%, so the selection's value would not survive: **refuted**.

## 5. Where the gap comes from

- (o) By position: 0.385 on positions 1 to 15, 0.249, 0.302, 0.267 after. By token: 0.257 after frequent tokens, 0.299 after rare [logq, final step].

## 6. Surprises

- (o) The re-mixing matrix ends at a norm of 50.3 from the identity (at 160,000 contexts and 1e-4 it was 39.1 for the baseline, 35.9 for the joint arm): it has not stopped growing.

## 7. Verdict

- **reference.** Test KL at exactly K 0.2867, -10.0% against the baseline at this rate on test. The end of its learning curve; under-trained even here, so by Amendment 1 (C) it decides no comparison alone. B4 stops at this length (the stop rule's limit).

