# Postmortem: il17-topk-pub-recon-fresh-b1-K1792-s42

The published form without the bypass at 64 a layer on Qwen3-1.7B. Sections 1 to 6 written before the test number
was read.

## 1. Health (observed, digest c)

Count exactly K. No spike. Flat at the end (+0.94% over the last 10% of steps). Training KL above validation by 6.0%.

## 2. Timeline

Slower start than the bypass form (2.84 at step 120 against 1.37), level with it by step 1,450 (0.628 against 0.647).

## 3. Comparison (observed)

Ahead of tuned top-k in the middle (0.628 against 0.645 at 1,450; 0.566 against 0.600 at 2,700), behind at the end
(0.567 against 0.510; validation at K 0.5910 against 0.5480, +7.9%).

## 4. Predictions

- validation KL 1.05 to 1.30 times the tuned baseline's, above the bypass form: **first part confirmed** (1.079);
  **second refuted** (below the bypass form, within noise).
- FVU below 0.468: **confirmed**: 0.391.
- KL weight settles within 500 steps: **refuted**: it keeps rising (0.68 over the last 10%).
- Muon trains: **confirmed**.

## 5. Where the gap comes from (inferred)

The schedule (section 3 and the bypass form's postmortem).

## 6. Surprises

On this model the bypass adds nothing at 64 a layer (the tuned baseline's bypass share is also small here, 0.023).

## 7. Verdict

Reference. Test KL 0.5898.
