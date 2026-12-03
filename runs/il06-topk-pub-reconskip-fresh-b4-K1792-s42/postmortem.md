# Postmortem: il06-topk-pub-reconskip-fresh-b4-K1792-s42

The published bypass form at 160,000 contexts (20,000 steps), 64 a layer, Qwen3-0.6B, against tuned top-k at the same
tokens (`il06-topk-rcorr-fresh-b4-lr0.0001-K1792-s42`). Sections 1 to 6 written before the test number was read.

## 1. Health (observed, digest c)

Count exactly K. Two spike windows of 439. Not improving at the end: validation KL changes by +0.32% of itself over
the last 10% of steps (flat). No train-validation gap.

## 2. Timeline

The probe KL falls fast early (1.63 at step 100, 0.529 at 950) and slowly late (0.422 at 4,350, 0.386 at 9,350, 0.375 at
20,000): most of the last 10,000 steps add 3%.

## 3. Comparison with tuned top-k at 160,000 contexts (observed, digest f of both)

Ahead until about step 10,000 (0.476 against 0.572 at 2,050; 0.386 against 0.435 at 9,350), behind at the end (0.375
against 0.343 on the probe batch; validation at K 0.3831 against 0.3510, +9.1%). The tuned run's cosine decay carries
it past in the second half; the published run, at its full rate throughout, plateaus.

## 4. Predictions (hypothesis.md)

- validation KL 10% to 20% below its own 40,000-context run (0.4277): **confirmed at the low end**: 0.3831, -10.4%.
- still at or above tuned top-k at 160,000 contexts: **confirmed**: 0.3831 against 0.3510.
- training KL still falling over the last 10%: **refuted**: flat.

## 5. Where the gap comes from (inferred)

The schedule. With no decay the recipe stops improving; the same holds at 128 a layer at 40,000 contexts (flat at the
end). Its level with tuned top-k at 64 a layer and 40,000 contexts came from catching it before its decay finished.

## 6. Surprises

None beyond section 5.

## 7. Verdict

Reference. At matched long training, our tuned top-k is the stronger comparator (9.1% lower). Test KL 0.3831 (tuned
0.3491).
