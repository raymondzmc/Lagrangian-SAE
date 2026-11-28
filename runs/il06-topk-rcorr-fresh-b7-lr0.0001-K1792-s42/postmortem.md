# Postmortem: il06-topk-rcorr-fresh-b7-lr0.0001-K1792-s42

Part B4 of Amendment 1, the last leg: every context of the fresh pool read once (297,000 contexts, 75.7M tokens, 7.4 times the old budget). Sections 1 to 6 were written from the digest before this run's test KL was read. (o) observed, (i) inferred. Noise line for one seed: 4.3%.

## 1. Health

- (o) Count exact. No non-finite value; 13 spike windows.
- (o) **Under-trained** by the amendment's rule: validation_kl still changes by -5.7% over the last 20% of tokens, at 7.4 times the old budget.
- (o) Validation 0.1% above training over the last 10% of steps (every context read once).

## 2. Timeline

- (o) Re-mixing matrix at 90% of its final change at step 15500 of 37125 [digest e].

## 3. Comparison

- (o) **0.3214 at exactly K** at rate 0.0001; the other rate gives 0.3271.
- (o) Against the same rate at 160,000 contexts (0.3510): -8.4%.

## 4. Predictions

- Lower than at 4 times the tokens: **confirmed** (-8.4%).
- Converged by the rule: **no** (-5.7% over the last 20% of tokens).
- At this length 3e-5 is at least as good as 1e-4: **refuted** for the baseline (0.3271 against 0.3214); for the joint arm 3e-5 is ahead (0.2856 against 0.2888), inside the noise.

## 5. Where the gap comes from

- (o) By position: 0.443 on positions 1 to 15, 0.296, 0.330, 0.298 after. By token: 0.272 after frequent tokens, 0.353 after rare [logq, final step].

## 6. Surprises

- (o) The re-mixing matrix ends at a norm of 53.4 from the identity (at 160,000 contexts and 1e-4 it was 39.1 for the baseline, 35.9 for the joint arm): it has not stopped growing.

## 7. Verdict

- **baseline.** Test KL at exactly K 0.3185. The end of its learning curve; under-trained even here, so by Amendment 1 (C) it decides no comparison alone. B4 stops at this length (the stop rule's limit).

