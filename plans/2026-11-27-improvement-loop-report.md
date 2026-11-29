# Improvement loop: final report

Brief: [2026-11-27-improvement-loop.md](2026-11-27-improvement-loop.md) with Amendments 1 and 2. Round log:
[2026-11-27-improvement-loop-log.md](2026-11-27-improvement-loop-log.md). Every run's digest, hypothesis and postmortem:
[runs/INDEX.md](../runs/INDEX.md). All tables below are generated from `runs/` by `scripts/improve_tables.py`
([tables](2026-11-27-improvement-loop-tables.md)) and `scripts/digest.py review`.

Written 29 Nov 2026, 10:20 UTC. The loop is closed: every run Amendments 1 and 2 asked for is in, no machine is live.

## Outcome

The method is lower than both baselines in every seed, at every count, on both models. Under the pass rule (lower
in every seed and at least 15% lower on average) it **beats top-k with the trained correction at 64 neurons a
layer on both models** (15.7% and 16.4% lower) and **falls short at 128 a layer on both** (13.9% and 13.6%
lower). It **does not beat the second baseline anywhere**: an untrained per-layer cut-off whose count is free to
vary by token (5% to 12% lower). So the method is **not done** as Amendment 1 defines it. It is reported as it
is; the form was frozen after round 6 and not tuned further.

Two things qualify every number:

- Mask arms keep K neurons a token **on average over tokens**; top-k keeps the same count at every token. A
  little under half of the method's lead over top-k comes from that freedom alone (the cut-off baseline has it
  and trains no selection).
- **No run was shown to converge.** Every arm is still improving at the end of training at the standard budget,
  and at 160,000 contexts all but one (the method on Qwen3-1.7B flattens at the end of its schedule; not checked
  at a second rate). Verdicts are at matched tokens.

## The method in ten lines

1. Replace every MLP of the model at once. In each layer a neuron is kept at a token if the magnitude of its
   activation, measured from its mean, exceeds its threshold; a dropped neuron is set to its mean.
2. Thresholds are per neuron, and are expressed in units of the layer's cut-off: the magnitude above which the
   layer keeps K / layers neurons a token on average on calibration text.
3. Every threshold starts at 1, so the mask starts as a plain magnitude cut-off per layer.
4. The trained correction of Shabalin and Piotrowski (re-mixing matrix from the identity, bypass matrix from the
   MLP's input and offset from zero) is added to each layer's output.
5. Thresholds and correction train together from the first step on the KL from the original model's output.
6. The thresholds' gradient comes from a rectangle kernel of width 0.5 around each threshold (0.2 is equivalent).
7. A multiplier updated by dual ascent (proportional and integral terms) holds the count at K from above.
8. Adam; thresholds at rate 0.005; the correction at 1e-4 on Qwen3-0.6B and 3e-5 on Qwen3-1.7B (each arm's rate
   is chosen on validation from the same grid); cosine schedule; 8 contexts an update (4 on Qwen3-1.7B).
9. At scoring one common scale on the thresholds, solved on validation text, brings the mean count to exactly K.
10. Trained numbers: the correction's (58.7M on Qwen3-0.6B, 234.9M on Qwen3-1.7B) plus one threshold a neuron
    (86,016 and 172,032): within the brief's limit of the baseline plus one number a neuron.

## Mechanism

The joint arm of 26 Nov measured each neuron in its own mean magnitude, so every neuron started kept on the same
share of tokens, far from magnitude ranking, and the mask ended far from it too (overlap with top-k 0.42; 73% of
kept neurons among the largest magnitudes of their token and layer). Measured in the layer's cut-off, the mask starts as magnitude ranking with
a count that varies by token, and the thresholds only have to learn the departures that pay. Three measurements
support this. (1) The untrained cut-off with the correction is already 7% to 8% below top-k on Qwen3-0.6B and 5%
to 9% on Qwen3-1.7B (three seeds), so the varying count alone is worth that. (2) Training the thresholds from
there adds 9.5% and 6.7% on Qwen3-0.6B and 11.7% and 5.1% on Qwen3-1.7B (64 and 128 a layer, three seeds); at
the end 86% of kept neurons are still among the largest magnitudes of their token and layer, and the thresholds
have moved 0.33 of their start, against 0.99 for the earlier arm (cross-run table). (3) Without the cut-off units
the same joint training is 5% to 6% worse on Qwen3-0.6B and 11% to 13% worse on Qwen3-1.7B, where it falls behind
the untrained cut-off. The lead does not come from a faster start: at 160,000 contexts it is the same size as at
40,000 (64 a layer: 16.1% against 16.6%; 128 a layer: 13.3% against 14.6%; on Qwen3-1.7B at
128 a layer 14.1% against 13.9%).

What was ruled out along the way (round log): the correction starving the thresholds of gradient; the bypass
carrying the output so that selection does not matter (no neurons kept gives KL 1.56); the split of K across
layers (worth under 2% alone); a learned scale inside a fixed-count top-k (harmful from scratch, 6% from a trained
baseline); holding the count from both sides; the kernel's width; the correction's and the thresholds' rates.

## Results

Generated; test KL. Mask arms keep K neurons a token on average over tokens; top-k keeps the same count at every token.

### The pass rule (lower in every seed and at least 15% lower on average), three seeds

| Model | Neurons a layer | Top-k | Cut-off | The method | Against top-k, by seed | Mean | Reading | Against the cut-off, by seed | Mean | Reading |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B | 64 | 0.4310 | 0.4012 | 0.3632 | -16.6%, -13.6%, -17.0% | -15.7% | beats | -9.9%, -8.2%, -10.4% | -9.5% | neither |
| Qwen3-0.6B | 128 | 0.3317 | 0.3060 | 0.2856 | -14.6%, -13.7%, -13.4% | -13.9% | neither | -7.5%, -5.3%, -7.1% | -6.7% | neither |
| Qwen3-1.7B | 64 | 0.5632 | 0.5331 | 0.4707 | -13.7%, -17.2%, -18.3% | -16.4% | beats | -9.0%, -11.5%, -14.5% | -11.7% | neither |
| Qwen3-1.7B | 128 | 0.4093 | 0.3727 | 0.3537 | -13.9%, -14.0%, -12.9% | -13.6% | neither | -5.5%, -4.3%, -5.6% | -5.1% | neither |

At 32 and 256 a layer (not worse on average):

| Model | Neurons a layer | Seeds | Top-k | Cut-off | The method | Against top-k | Against the cut-off |
|---|---|---|---|---|---|---|---|
| Qwen3-0.6B | 32 | 42 | 0.5413 | 0.5119 | 0.4544 | -16.0% | -11.2% |
| Qwen3-0.6B | 256 | 42 | 0.2565 | 0.2355 | 0.2236 | -12.8% | -5.1% |
| Qwen3-1.7B | 32 | 42 | 0.7084 | 0.6715 | 0.6288 | -11.2% | -6.4% |
| Qwen3-1.7B | 256 | 42 | 0.2958 | 0.2659 | 0.2593 | -12.3% | -2.5% |

### Every arm at every setting

Test KL, mean over the seeds run (the seeds in brackets). Trained numbers: what the optimiser updates.

### Qwen3-0.6B (40,000 contexts)

| Arm | Trained numbers | 32 a layer (1.04%) | 64 a layer (2.08%) | 128 a layer (4.17%) | 256 a layer (8.33%) |
|---|---|---|---|---|---|
| Top-k + trained correction (same count at every token) | 58,748,928 | 0.5455 [42, 0, 1] | 0.4310 [42, 0, 1] | 0.3317 [42, 0, 1] | 0.2539 [42, 0, 1] |
| Cut-off per layer, untrained, kept calibrated + trained correction | 58,748,928 | 0.5119 [42] | 0.4012 [42, 0, 1] | 0.3060 [42, 0, 1] | 0.2355 [42] |
| The method: per-neuron thresholds in the layer's cut-off + trained correction | 58,834,944 | 0.4544 [42] | 0.3632 [42, 0, 1] | 0.2856 [42, 0, 1] | 0.2236 [42] |
| The method with kernel width 0.2 | 58,834,944 | 0.4586 [42] | 0.3618 [42, 0, 1] | 0.2886 [42, 0, 1] | 0.2252 [42] |
| Earlier joint arm (thresholds in each neuron's own scale) | 58,834,944 | 0.4676 [42] | 0.3776 [42, 0, 1] | 0.2985 [42] | 0.2455 [42] |
| Cut-off per layer, calibrated once (count drifts) | 58,748,928 | 0.5307 [42] | 0.4037 [42, 0, 1] | 0.3059 [42, 0, 1] | 0.2402 [42] |
| The method without the correction | 86,016 | not run | 0.9546 [42] | 0.6404 [42] | not run |
| Earlier mask alone | 86,016 | not run | 0.9881 [42] | 0.6769 [42] | not run |
| Top-k alone (nothing trained) | 0 | not run | 2.6327 [42] | 1.4917 [42] | not run |

### Qwen3-1.7B (20,000 contexts)

| Arm | Trained numbers | 32 a layer (0.52%) | 64 a layer (1.04%) | 128 a layer (2.08%) | 256 a layer (4.17%) |
|---|---|---|---|---|---|
| Top-k + trained correction (same count at every token) | 234,938,368 | 0.7084 [42] | 0.5632 [42, 0, 1] | 0.4093 [42, 0, 1] | 0.2958 [42] |
| Cut-off per layer, untrained, kept calibrated + trained correction | 234,938,368 | 0.6715 [42] | 0.5331 [42, 0, 1] | 0.3727 [42, 0, 1] | 0.2659 [42] |
| The method: per-neuron thresholds in the layer's cut-off + trained correction | 235,110,400 | 0.6288 [42] | 0.4707 [42, 0, 1] | 0.3537 [42, 0, 1] | 0.2593 [42] |
| The method with the correction at 1e-4 (Qwen3-1.7B) | 235,110,400 | not run | 0.4918 [42] | 0.4095 [42] | not run |
| Earlier joint arm (thresholds in each neuron's own scale) | 235,110,400 | not run | 0.5359 [42] | 0.3893 [42] | not run |
| Cut-off per layer, calibrated once (count drifts) | 234,938,368 | not run | 0.5785 [42] | 0.3957 [42] | not run |
| The method without the correction | 172,032 | not run | 1.2174 [42] | 0.8119 [42] | not run |

### Remove-one ablation (seed 42; the change against the method in brackets)

| Removed | Qwen3-0.6B, 64 | Qwen3-0.6B, 128 | Qwen3-1.7B, 64 | Qwen3-1.7B, 128 |
|---|---|---|---|---|
| Nothing (the method) | 0.3573 | 0.2823 | 0.4726 | 0.3498 |
| The thresholds' training (the cut-off baseline) | 0.3964 (+10.9%) | 0.3053 (+8.2%) | 0.5191 (+9.8%) | 0.3699 (+5.8%) |
| The cut-off units (earlier joint arm) | 0.3769 (+5.5%) | 0.2985 (+5.7%) | 0.5359 (+13.4%) | 0.3893 (+11.3%) |
| Kernel width 0.5 (back to 0.2) | 0.3570 (-0.1%) | 0.2872 (+1.8%) | not run | not run |
| The correction | 0.9546 (+167.1%) | 0.6404 (+126.9%) | 1.2174 (+157.6%) | 0.8119 (+132.1%) |

### 160,000 contexts at 128 a layer (seed 42)

| Model | Arm | Short run (contexts) | 160,000 contexts | Against top-k at 160,000 |
|---|---|---|---|---|
| Qwen3-0.6B | The method | 0.2823 (40,000) | 0.2339 | -13.3% |
| Qwen3-0.6B | Top-k + trained correction | 0.3303 (40,000) | 0.2698 | - |
| Qwen3-0.6B | Cut-off, kept calibrated | 0.3058 (40,000) | 0.2585 | -4.2% |
| Qwen3-1.7B | The method | 0.3498 (20,000) | 0.2694 | -14.1% |
| Qwen3-1.7B | Top-k + trained correction | 0.4063 (20,000) | 0.3137 | - |

At 64 a layer on Qwen3-0.6B (round 5, kernel width 0.2): the method 0.2929 against top-k's 0.3491 at 160,000 contexts, -16.1%; at 40,000 contexts 0.3570 against 0.4282, -16.6%.

### The best form with the same count at every token (Qwen3-0.6B, 64 a layer, seed 42)

| Arm | Trained numbers | Test KL |
|---|---|---|
| Top-k + trained correction, 40,000 contexts | 58,748,928 | 0.4282 |
| Learned split of K across layers (one shift a layer), 40,000 contexts | 58,748,956 | 0.4177 |
| Top-k + trained correction, continued 40,000 more contexts | 58,748,928 | 0.3984 |
| Learned split, from the same start, continued | 58,748,956 | 0.3839 |
| Learned split and a trained scale per neuron, from the same start, continued | 58,834,972 | 0.3740 |


## Cross-run table (seed 42; validation; columns defined in `runs/SCHEMA.md`)

Generated by `scripts/digest.py review`. Each run links to its postmortem; all are listed in [runs/INDEX.md](../runs/INDEX.md).

| run | validation KL at K | against baseline | falling at the end | selection at 90% (step) | re-mixing at 90% (step) | selection moved | overlap with top-k | inside own-count top-k | overlap with reference mask | bypass share | kept-neuron share | re-mixing change | half-batch sign agreement | scale for exactly K |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| [il06-topk-rcorr-fresh-b1-lr0.0001-K1792-s42](../runs/il06-topk-rcorr-fresh-b1-lr0.0001-K1792-s42/postmortem.md) | 0.430 | - | -1.8% | - | 2300 | - | 1.00 | 1.00 | - | 0.0701 | 0.565 | 18.4 | - | 1.00 |
| [il06-cutoff-track-rcorr-fresh-b1-lr0.0001-K1792-s42](../runs/il06-cutoff-track-rcorr-fresh-b1-lr0.0001-K1792-s42/postmortem.md) | 0.398 | -7.5% | -2.6% | - | 2250 | - | 0.736 | 1.00 | - | 0.0702 | 0.563 | 17.8 | - | 0.997 |
| [il06-joint-cut-bw0.5-thr0.005-fresh-b1-K1792-s42](../runs/il06-joint-cut-bw0.5-thr0.005-fresh-b1-K1792-s42/postmortem.md) | 0.361 | -16.2% | -3.5% | 950 | 2200 | 0.329 | 0.532 | 0.863 | - | 0.0641 | 0.587 | 17.1 | 0.501 | 0.997 |
| [il06-joint-cut-thr0.005-fresh-b1-K1792-s42](../runs/il06-joint-cut-thr0.005-fresh-b1-K1792-s42/postmortem.md) | 0.358 | -16.8% | -3.4% | 850 | 2200 | 0.302 | 0.545 | 0.863 | - | 0.0644 | 0.584 | 17.0 | 0.500 | 0.995 |
| [il06-joint-fresh-b1-lr0.0001-K1792-s42](../runs/il06-joint-fresh-b1-lr0.0001-K1792-s42/postmortem.md) | 0.381 | -11.6% | -1.4% | 1900 | 2450 | 0.986 | 0.418 | 0.725 | - | 0.0617 | 0.582 | 15.8 | 0.499 | 0.997 |
| [il06-mask-cut-bw0.5-thr0.005-fresh-b1-K1792-s42](../runs/il06-mask-cut-bw0.5-thr0.005-fresh-b1-K1792-s42/postmortem.md) | 0.957 | +122.4% | -0.0% | 2400 | - | 0.435 | 0.425 | 0.678 | - | 0 | 0.530 | - | 0.506 | 0.997 |
| [il06-topk-rcorr-fresh-b1-lr0.0001-K3584-s42](../runs/il06-topk-rcorr-fresh-b1-lr0.0001-K3584-s42/postmortem.md) | 0.334 | - | -1.8% | - | 2100 | - | 1.00 | 1.00 | - | 0.0635 | 0.595 | 18.0 | - | 1.00 |
| [il06-cutoff-track-rcorr-fresh-b1-lr0.0001-K3584-s42](../runs/il06-cutoff-track-rcorr-fresh-b1-lr0.0001-K3584-s42/postmortem.md) | 0.307 | -8.1% | -1.1% | - | 2150 | - | 0.771 | 1.00 | - | 0.0628 | 0.596 | 17.4 | - | 0.997 |
| [il06-joint-cut-bw0.5-thr0.005-fresh-b1-K3584-s42](../runs/il06-joint-cut-bw0.5-thr0.005-fresh-b1-K3584-s42/postmortem.md) | 0.284 | -15.0% | -1.5% | 750 | 2050 | 0.280 | 0.620 | 0.884 | - | 0.0594 | 0.607 | 16.9 | 0.501 | 1.00 |
| [il06-joint-cut-thr0.005-fresh-b1-K3584-s42](../runs/il06-joint-cut-thr0.005-fresh-b1-K3584-s42/postmortem.md) | 0.290 | -13.2% | -1.5% | 900 | 2100 | 0.270 | 0.633 | 0.885 | - | 0.0593 | 0.607 | 16.8 | 0.503 | 0.992 |
| [il06-joint-fresh-b1-lr0.0001-K3584-s42](../runs/il06-joint-fresh-b1-lr0.0001-K3584-s42/postmortem.md) | 0.300 | -10.1% | -1.5% | 1750 | 2200 | 1.03 | 0.492 | 0.763 | - | 0.0553 | 0.605 | 15.5 | 0.502 | 1.00 |
| [il06-mask-cut-bw0.5-thr0.005-fresh-b1-K3584-s42](../runs/il06-mask-cut-bw0.5-thr0.005-fresh-b1-K3584-s42/postmortem.md) | 0.645 | +93.2% | -0.3% | 2200 | - | 0.373 | 0.495 | 0.724 | - | 0 | 0.553 | - | 0.502 | 0.995 |
| [il06-joint-layerthr-fresh-b1-K1792-s42](../runs/il06-joint-layerthr-fresh-b1-K1792-s42/postmortem.md) | 0.391 | -9.3% | -2.7% | 460 | 2350 | 0.465 | 0.508 | 1.00 | - | 0.0645 | 0.586 | 17.3 | 0.643 | 1.00 |
| [il06-joint-cut-eq-thr0.005-fresh-b1-K1792-s42](../runs/il06-joint-cut-eq-thr0.005-fresh-b1-K1792-s42/postmortem.md) | 0.373 | -13.3% | -2.6% | 230 | 2100 | 0.302 | 0.552 | 0.866 | - | 0.0658 | 0.584 | 17.6 | 0.502 | 0.995 |
| [il06-split-lr0.01-fresh-b1-K1792-s42](../runs/il06-split-lr0.01-fresh-b1-K1792-s42/postmortem.md) | 0.422 | -1.9% | -1.7% | 1150 | 2350 | 0.398 | 0.510 | 1.00 | - | 0.0643 | 0.584 | 17.7 | 0.893 | 1.00 |
| [il06-scaled-split-cont-lr0.001-K1792-s42](../runs/il06-scaled-split-cont-lr0.001-K1792-s42/postmortem.md) | 0.376 | -5.9% | -1.8% | 4250 | - | 0.0794 | 0.564 | 0.902 | - | 0.0695 | 0.563 | 18.9 | 0.502 | 1.00 |
| [il17-topk-rcorr-fresh-b1-lr0.0001-K1792-s42](../runs/il17-topk-rcorr-fresh-b1-lr0.0001-K1792-s42/postmortem.md) | 0.548 | - | -4.3% | - | 2450 | - | 1.00 | 1.00 | - | 0.0232 | 0.559 | 27.2 | - | 1.00 |
| [il17-cutoff-track-rcorr-fresh-b1-lr0.0001-K1792-s42](../runs/il17-cutoff-track-rcorr-fresh-b1-lr0.0001-K1792-s42/postmortem.md) | 0.521 | -5.0% | -3.7% | - | 2250 | - | 0.721 | 1.00 | - | 0.0240 | 0.559 | 28.7 | - | 0.995 |
| [il17-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-K1792-s42](../runs/il17-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-K1792-s42/postmortem.md) | 0.473 | -13.7% | -3.5% | 310 | 2550 | 0.395 | 0.560 | 0.863 | - | 0.0140 | 0.541 | 9.30 | 0.500 | 0.991 |
| [il17-joint-fresh-b1-lr3e-05-K1792-s42](../runs/il17-joint-fresh-b1-lr3e-05-K1792-s42/postmortem.md) | 0.536 | -2.2% | -2.4% | 1050 | 2450 | 1.65 | 0.325 | 0.609 | - | 0.0183 | 0.525 | 11.5 | 0.495 | 1.00 |
| [il17-topk-rcorr-fresh-b1-lr3e-05-K3584-s42](../runs/il17-topk-rcorr-fresh-b1-lr3e-05-K3584-s42/postmortem.md) | 0.405 | - | -3.1% | - | 2500 | - | 1.00 | 1.00 | - | 0.0125 | 0.570 | 9.76 | - | 1.00 |
| [il17-cutoff-track-rcorr-fresh-b1-lr3e-05-K3584-s42](../runs/il17-cutoff-track-rcorr-fresh-b1-lr3e-05-K3584-s42/postmortem.md) | 0.368 | -9.0% | -0.9% | - | 2400 | - | 0.735 | 1.00 | - | 0.0135 | 0.575 | 10.5 | - | 0.995 |
| [il17-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-K3584-s42](../runs/il17-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-K3584-s42/postmortem.md) | 0.349 | -13.9% | -4.9% | 310 | 2350 | 0.335 | 0.609 | 0.883 | - | 0.0129 | 0.584 | 10.3 | 0.502 | 0.992 |
| [il17-joint-fresh-b1-lr3e-05-K3584-s42](../runs/il17-joint-fresh-b1-lr3e-05-K3584-s42/postmortem.md) | 0.388 | -4.3% | -3.5% | 1800 | 2400 | 1.44 | 0.395 | 0.664 | - | 0.0134 | 0.574 | 10.2 | 0.500 | 1.00 |

## Rounds, in one line each

| Round | Question | Result | Decision |
|---|---|---|---|
| 0 | Tools | Probe, digest, query tool, glossary, index built and checked on full-size runs | - |
| 1 | Why does the mask's gain vanish under the correction? (154 a layer) | Not gradient starvation, not the bypass, not scoring; every arm under-trained; the kept set drifts towards top-k | Diagnose further |
| 2 | Which change to the joint arm helps? | Thresholds in the layer's cut-off 10% to 13% below top-k; a scale inside fixed-count top-k harmful; second pass over the text memorises | Candidate: cut-off units |
| Part B | Is the training set-up sound? (Amendment 1) | Noise 1.4% (data order); 8 contexts an update; correction at 1e-4; fresh text read once; nothing converges at 297,000 contexts | Set-up fixed |
| 3 | Cut-off units, learned split, learned scale (64 a layer) | Cut-off units at rate 0.005: 16.8% below top-k; split alone under 2%; scale 6% from a trained baseline | Keep cut-off units |
| 4 | Does it hold on three seeds and at other counts? | 64 a layer 16.1% (beats); 128 a layer 13.0% (neither) | Keep |
| 5 | Can 128 be closed with one change? | Kernel width 0.5: 2.1% on one seed; two-sided count worse; rates flat; lead holds at 160,000 contexts | Try width on more seeds |
| 6 | Is the kernel's width a lever? | No: 0.5 and 0.2 are equivalent over seeds and counts | Form frozen (Amendment 2) |
| A2-B | The variable-count baseline | As first built its count drifts to up to 2.6 times K; kept calibrated it is 5% to 9% below top-k, and the method 5% to 12% below it | Second baseline |
| A2-D | Qwen3-1.7B | The same pattern as Qwen3-0.6B: beats top-k at 64, 13.6% at 128 | Reported |
| A2-E, F | Reference without the correction; ablation; long runs | Every component but the kernel's width pays for itself; the lead holds at 160,000 contexts | Reported |

## What differs from the brief, and caveats

- **Qwen3-1.7B, the correction's rate.** Amendment 2 fixes the method's correction at 1e-4. On Qwen3-1.7B every
  arm was given the same four rates and each is reported at its best on validation: 3e-5 for the method, 1e-4
  (64) and 3e-5 (128) for both baselines. At 1e-4 the method is 10.2% below top-k at 64 a layer and 0.8% above it
  at 128 (seed 42 only).
- **The cut-off baseline** is reported in two versions. Calibrated once, its count drifts while the correction
  trains (to 1.2 to 2.0 times K on Qwen3-0.6B, 1.6 to 2.6 times on Qwen3-1.7B) and it is scored far from where it
  trained. Kept calibrated (each layer's cut-off follows the batch; nothing about the selection is trained) it
  holds K within 0.5%. The method is judged against the calibrated one, which is the stronger of the two.
- **Noise on Qwen3-1.7B.** The data order alone moves a run by up to 4.7% there (1.4% on Qwen3-0.6B), so only
  three-seed results are read on that model; single-seed cells (32, 256, the ablation, the long runs) are
  indications.
- **32 and 256 a layer** have one seed of the method (three of top-k on Qwen3-0.6B). "Not worse on average" holds
  on that seed on both models (11% to 16% lower than top-k).
- **The best form with the same count at every token** was only developed on Qwen3-0.6B at 64 a layer (round 3):
  a learned split of K across layers with a trained scale per neuron, started from a trained baseline, is 6.1%
  below that baseline continued for the same tokens. Nothing with an exact count came near the method.
- **30% of a layer**, kept as one reference cell by Amendment 1, was run in rounds 1 and 2 only (old text, the
  earlier joint arm: 27.8% below top-k) and not with the frozen form.
- **The long runs' third arm.** The cut-off baseline at 160,000 contexts was run on Qwen3-0.6B only.
- **Postmortems.** Sections 1 to 6 were written from validation numbers before the test KL was read, except
  where a postmortem says otherwise (part B's first wave and the six seeds of the method on Qwen3-1.7B, where
  both were printed together; nothing was chosen on test). The 100-step check runs have no postmortem.
- **Three mistakes of mine cost money:** uncommitted edits during a launch twice left a replacement machine idle
  (rounds 2 and E, about $3.30), and the first launch of the calibrated cut-off failed on every machine because
  its unit test never differentiated ($3.25).

## Cost

| Part | Cost |
|---|---|
| Before the cap was set (round 0, round 1 and part of round 2, 27 Nov) | $11.32 |
| Under the $200 cap (28 Nov 00:51 UTC to 29 Nov 10:16 UTC) | $152.37 |
| **Total** | **$163.69** |

The account held $275.72 when the cap was set and holds $123.35 now; the floor was $75.72. About $7 of the total was lost to my mistakes and to machines that failed.
All machines are destroyed; the account lists none.

