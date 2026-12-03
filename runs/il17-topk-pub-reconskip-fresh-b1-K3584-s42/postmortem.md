# Postmortem: il17-topk-pub-reconskip-fresh-b1-K3584-s42

The published bypass form at 128 a layer on Qwen3-1.7B, against tuned top-k `il17-topk-rcorr-fresh-b1-lr3e-05-K3584-s42`
(whose correction runs at 3e-5, chosen on validation; the recipe fixes 1e-4). Sections 1 to 6 written before the test
number was read.

## 1. Health (observed, digest c)

Count exactly K. One spike window. Still improving at the end (-5.75% over the last 10% of steps): under-trained.

## 2. Timeline

Probe KL 0.570 by step 220, then a long stall (0.572 at 420, 0.564 at 800) before falling again (0.490 at 1,450, 0.467
at 5,000).

## 3. Comparison (observed, digest f of both)

Behind tuned top-k from step 220 on (0.564 against 0.485 at 800; 0.488 against 0.425 at 2,700; 0.467 against 0.380 at
the end). Validation at K 0.4926 against 0.4049, +21.7%. Unlike the other published runs it never leads.

## 4. Predictions (hypothesis.md)

- validation KL 1.00 to 1.15 times the tuned baseline's, below the form without the bypass: **refuted on both**:
  1.217 times, above the form without the bypass (0.4524).
- FVU below the tuned baseline's 0.324: **confirmed**: 0.247.
- training KL still falling at the end: **confirmed**.
- Muon trains: **confirmed**.

## 5. Where the gap comes from (inferred)

The stall between steps 220 and 800 at the full rate of 1e-4: the tuned baseline on this model and count was chosen at
3e-5 because 1e-4 was worse on validation (the improvement loop's rate grid), and the recipe's fixed 1e-4 shows the
same. One seed; the gap to the form without the bypass (8.9%) is inside this model's 14% noise line.

## 6. Surprises

The bypass form is the worse published form again on Qwen3-1.7B (as at 64 a layer), now by more.

## 7. Verdict

Reference. Tuned top-k stays the comparator. Test KL 0.4920 (tuned 0.4063).
