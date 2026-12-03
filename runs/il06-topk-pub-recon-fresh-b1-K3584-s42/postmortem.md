# Postmortem: il06-topk-pub-recon-fresh-b1-K3584-s42

The published form without the bypass (re-mixing and offset), 128 a layer, Qwen3-0.6B. Sections 1 to 6 written before
the test number was read.

## 1. Health (observed, digest c)

Count exactly K. No spike. Nearly flat at the end (-0.63% over the last 10% of steps). No train-validation gap.

## 2. Timeline

Re-mixing keeps changing to the end (38.0 from the identity, the largest of the three runs at this count).

## 3. Comparison (observed, digest f)

Behind the bypass form at every logged step (0.467 against 0.404 at step 800; 0.360 against 0.333 at the end) and
behind the tuned baseline from step 2700 (0.373 against 0.387 there, 0.360 against 0.318 at the end).

## 4. Predictions

- validation KL 1.05 to 1.30 times the tuned baseline's, above the bypass form: **confirmed**: 0.3663, 1.097 times.
- FVU below 0.385: **confirmed**: 0.262.
- KL weight settles within 500 steps: **refuted**: it keeps rising (0.72 over the last 10%).
- Muon trains: **confirmed**.

## 5. Where the gap comes from (inferred)

As at 64 a layer: without the bypass a map of the kept neurons' output is all the correction has. The gap to the
bypass form is smaller at 128 (7.6%) than at 64 (16.2%), as more is kept.

## 6. Surprises

None beyond 64 a layer's.

## 7. Verdict

Reference: the weaker published form. Test KL 0.3636.
