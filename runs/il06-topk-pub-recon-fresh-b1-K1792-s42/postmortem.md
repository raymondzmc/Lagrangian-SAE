# Postmortem: il06-topk-pub-recon-fresh-b1-K1792-s42

Top-k + trained correction as published without the bypass (re-mixing and offset only; FVU plus matched KL; Muon and
Adam at 1e-4, no decay) at 64 a layer on Qwen3-0.6B. Sections 1 to 6 written before the test number was read.

## 1. Health (observed, digest c)

Count exactly K. No spike. Validation KL changes by -0.72% of itself over the last 10% of steps: nearly flat, the
flattest of the three top-k runs at this count. No train-validation gap.

## 2. Timeline (observed, digest e)

Re-mixing matrix at 90% of its final change at step 4050; best probe KL at the last step (0.489).

## 3. Comparison (observed, digest f)

Behind both the tuned baseline and the bypass form from step 800 on (probe KL 0.611 at step 1450 against 0.567 and
0.501; 0.489 at the end against 0.422 and 0.415). The re-mixing matrix moves furthest of the three (42.4).

## 4. Predictions

- validation KL 1.05 to 1.30 times the tuned baseline's (0.452 to 0.560), above the bypass form: **confirmed**:
  0.4970, 1.155 times, above the bypass form's 0.4277.
- FVU below 0.469: **confirmed**: 0.351.
- KL weight settles within 500 steps: **refuted**: it rises from 0.09 to 0.58 by step 1000 and keeps rising (0.77 at
  step 4000).
- Muon trains: **confirmed**.

## 5. Where the gap comes from (inferred)

Without the bypass, a linear map of the 64 kept neurons' output is all the correction has; the bypass form and our
tuned baseline both carry 7% to 16% of each layer's output through the bypass (digests). The run is nearly flat at the
end, so more steps would not close a 15% gap.

## 6. Surprises

The KL weight keeps rising: the FVU falls slowly and the KL falls faster, so the reconstruction term's share of the
gradient shrinks over training.

## 7. Verdict

Reference: the weaker published form. Not the comparator. Test KL 0.4941.
