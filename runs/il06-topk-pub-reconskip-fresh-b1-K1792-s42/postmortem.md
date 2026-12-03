# Postmortem: il06-topk-pub-reconskip-fresh-b1-K1792-s42

Top-k + trained correction as published (re-mixing, bypass and offset; FVU plus matched KL; Muon and Adam at 1e-4, no
decay) at 64 a layer on Qwen3-0.6B, against our tuned baseline `il06-topk-rcorr-fresh-b1-lr0.0001-K1792-s42`.
Sections 1 to 6 were written from the digest and metrics.jsonl before the test number was read.

## 1. Health (observed, digest c)

Count exactly K (top-k). One spike (step 2400, one batch at 1.13 nats). Still improving at the end: validation KL
falls 7.2% of itself over the last 10% of steps (the tuned baseline falls 1.8% there): **under-trained**, more so
than the baseline, as its rate never decays. No train-validation gap (-1.4%).

## 2. Timeline (observed, digest e)

Bypass share at 90% of its final value at step 3300, re-mixing at 90% of its change at 3950, bypass norm at 4050;
best probe KL at the last logged steps (4850). The correction never stops changing.

## 3. Comparison with the tuned baseline (observed, digest f of both runs)

The published run leads through the middle of training: probe validation KL 0.542 against 0.611 at step 800, 0.443
against 0.496 at step 2700. The tuned baseline, whose rate decays (cosine to 0.1), closes the gap in the last half:
0.415 against 0.422 at step 5000. The re-mixing matrix moves 33.2 from the identity (tuned: 18.4) and the bypass
carries 0.158 of what the layers write (tuned: 0.070).

## 4. Predictions (hypothesis.md)

- validation KL between 1.00 and 1.15 times the tuned baseline's (0.430 to 0.495): **refuted at the low end**: 0.4277,
  0.994 times (-0.6%), inside the one-seed noise line (4.3%).
- mean per-layer FVU below the tuned baseline's 0.469: **confirmed**: 0.234 over the last 10% of logged steps.
- the KL weight settles within 500 steps and the training KL still falls at the end: **partly**: the weight goes from
  0.09 to 0.54 by step 1000 and drifts to 0.62 by step 4000 (it follows the ratio FVU / KL, both still falling); the
  training KL still falls (confirmed).
- Muon trains (loss below half its first value within 1,000 steps): **confirmed** (KL 5.6 to 0.54 by step 800).

## 5. Where the gap comes from (inferred)

There is no gap at the end. The published run's larger bypass share and larger change of the re-mixing matrix
(section 3) are the reconstruction term's doing: it asks the bypass to carry what the kept neurons do not, and
the bypass happens to help the KL as well. Its lead in the middle and its still-falling end suggest that with a
decaying rate it would end lower; not tested (the recipe says no decay).

## 6. Surprises

- The published recipe, trained partly for reconstruction, matches a baseline tuned on KL alone. The reconstruction
  term does not cost KL with the bypass present (compare the form without it: 15.5% worse).
- Muon moves the matrices about twice as far as Adam at the same rate.

## 7. Verdict

Reference. At 64 a layer on Qwen3-0.6B the comparator "top-k + trained correction" is this run (lower validation
KL, 0.4277 against 0.4304), within the one-seed noise line, so its seeds 0 and 1 are not run and the pass-rule table
stays against the tuned baseline. Test KL 0.4267 (tuned 0.4282).
