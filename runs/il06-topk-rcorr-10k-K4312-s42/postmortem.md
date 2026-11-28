# Postmortem: il06-topk-rcorr-10k-K4312-s42

Sections 1 to 6 were written from `digest.md` and `scripts/logq.py` before this run's test KL was read. (o) is observed, (i) is inferred. "digest c" means section c of this run's digest; a logq citation gives the metric and step.

## 1. Health

- (o) Count exact. No non-finite value; 18 spike windows.
- (o) **Under-trained:** validation_kl still falls by 4.27% over the last 10% of steps, a steeper slope than at 5,000 steps (2.51%) [digest c].
- (o) **Validation is 10.6% above training over the last 10% of steps**; at 5,000 steps it was 4.0% below. The second pass over the 40,000 contexts is partly remembered [digest c].

## 2. Timeline

- (o) Re-mixing matrix at 90% of its final change at step 4,350; it ends at a norm of 24.5 against 17.6 at 5,000 steps [digest e, review table].

## 3. Comparison

- (o) **0.285 at exactly K against 0.309 at 5,000 steps: 7.8% lower** for twice the tokens [digest d].
- (o) At matched tokens the longer run is behind the shorter one all the way: probe KL 0.408 at step 2,700 (0.375 in the 5,000-step run) and 0.349 at step 5,000 (0.294). The cosine schedule is stretched, so at any step before its end the longer run is at a higher rate (i). A run's value at an intermediate step is therefore not its value at that length.

## 4. Predictions

- More than 5% below the 5,000-step baseline: **confirmed** (7.8%).
- Still improving at the end, by less: **refuted**: by more (4.27%).
- Train-validation gap stays negative: **refuted** (+10.6%).

## 5. Where the gap comes from

- (o) By position and token it improves on the 5,000-step run everywhere: 0.395 on positions 1 to 15 (0.422), 0.239 after frequent tokens (0.260), 0.302 after rare (0.325) [logq, final step].

## 6. Surprises

- (o) Twice the tokens gives about 8%, and the slope has not flattened. Convergence is not near at 10,000 steps.
- (o) The gap between training and validation KL changes sign in the second pass, as B2's read on the training contexts foretold. Longer runs on the same 40,000 contexts measure fitting and memorising together.

## 7. Verdict

- **reference.** Test KL 0.2830, 7.8% below the 5,000-step baseline. Reference for B4: twice the tokens gives 8%, the slope at the end is steeper than at 5,000 steps, and the second pass over the same contexts turns the train-validation gap positive. Next: longer runs on fresh text.
