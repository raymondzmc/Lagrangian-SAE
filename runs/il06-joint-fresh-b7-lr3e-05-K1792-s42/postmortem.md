# Postmortem: il06-joint-fresh-b7-lr3e-05-K1792-s42

Part B4 of Amendment 1, the last leg: every context of the fresh pool read once (297,000 contexts, 75.7M tokens, 7.4 times the old budget). Sections 1 to 6 were written from the digest before this run's test KL was read. (o) observed, (i) inferred. Noise line for one seed: 4.3%.

## 1. Health

- (o) Count -0.5% from K. No non-finite value; 19 spike windows.
- (o) **Under-trained** by the amendment's rule: validation_kl still changes by -5.7% over the last 20% of tokens, at 7.4 times the old budget.
- (o) Validation 1.9% below training over the last 10% of steps (every context read once).

## 2. Timeline

- (o) Re-mixing matrix at 90% of its final change at step 17550 of 37125 [digest e].

## 3. Comparison

- (o) **0.2856 at exactly K** at rate 3e-05; the other rate gives 0.2888.
- (o) Against the same rate at 160,000 contexts (0.3146): -9.2%.
- (o) **Against the baseline at the same rate (0.3271): -12.7%** at matched tokens; final slopes -5.7% (this run) and -3.1% (baseline). Each arm at its best rate: 0.2856 against 0.3214, 11.2% lower.

## 4. Predictions

- Lower than at 4 times the tokens: **confirmed** (-9.2%).
- Converged by the rule: **no** (-5.7% over the last 20% of tokens).
- Lead between 9% and 16% again: **confirmed** (-12.7%). Under 4.3%, so the selection's value would not survive: **refuted**.

## 5. Where the gap comes from

- (o) By position: 0.378 on positions 1 to 15, 0.262, 0.290, 0.267 after. By token: 0.264 after frequent tokens, 0.292 after rare [logq, final step].

## 6. Surprises

- (o) The re-mixing matrix ends at a norm of 20.0 from the identity (at 160,000 contexts and 1e-4 it was 39.1 for the baseline, 35.9 for the joint arm): it has not stopped growing.

## 7. Verdict

- **reference.** Test KL at exactly K 0.2842, -12.5% against the baseline at this rate on test. The end of its learning curve; under-trained even here, so by Amendment 1 (C) it decides no comparison alone. B4 stops at this length (the stop rule's limit).

