# Postmortem: il17-topk-pub-recon-fresh-b1-K3584-s42

The published form without the bypass at 128 a layer on Qwen3-1.7B. Sections 1 to 6 written before the test number
was read.

## 1. Health (observed, digest c)

Count exactly K. No spike. Still improving at the end (-2.02% over the last 10% of steps).

## 2. Timeline

Slow start (1.39 at step 120 against the bypass form's 0.803), past the bypass form by step 420 (0.584 against 0.572 is
level; 0.499 against 0.564 at 800).

## 3. Comparison (observed)

Behind tuned top-k throughout (0.499 against 0.485 at 800; 0.441 against 0.425 at 2,700; 0.438 against 0.380 at the
end). Validation at K 0.4524 against 0.4049, +11.7%.

## 4. Predictions

- validation KL 1.05 to 1.30 times the tuned baseline's, above the bypass form: **first part confirmed** (1.117);
  **second refuted** (below it).
- FVU below 0.324: **confirmed**: 0.310 (barely).
- KL weight settles within 500 steps: **refuted** (rising to 0.70).
- Muon trains: **confirmed**.

## 5. Where the gap comes from (inferred)

The fixed rate (as for the bypass form) and the schedule.

## 6. Surprises

None beyond the bypass form's.

## 7. Verdict

Reference. Test KL 0.4535.
