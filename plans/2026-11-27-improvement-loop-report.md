# Learned neuron mask + trained correction against top-k + trained correction: final report

One report for the whole improvement loop (27 Nov to 1 Dec 2026) on Qwen3-0.6B, Qwen3-1.7B and Qwen2.5-0.5B: the
method, every result, the evaluations beyond KL, the caveats and the cost. It stands alone; the round log
([2026-11-27-improvement-loop-log.md](2026-11-27-improvement-loop-log.md)) and each run's digest and postmortem
([runs/INDEX.md](../runs/INDEX.md)) are the evidence behind it. Every table under "Results" is generated from
`runs/` by `scripts/improve_tables.py`; the brief and its two amendments are in
[2026-11-27-improvement-loop.md](2026-11-27-improvement-loop.md).

Last updated 3 Dec 2026. Nothing is running; no machine is rented.

## Outcome

The method gives a lower KL than both baselines in every seed, at every count (32, 64, 128 and 256 neurons a
layer), on both Qwen3 models. Under the pass rule (lower in every seed and at least 15% lower on average, three
seeds) it **beats top-k with the trained correction at three of the eight settings**: 32 and 64 a layer on
Qwen3-0.6B (16.5% and 15.7% lower) and 64 a layer on Qwen3-1.7B (16.4%). At 128 a layer it is 13.9% and 13.6%
lower, and at the remaining settings 11% to 12%. It **does not beat the second baseline anywhere**: an untrained
per-layer cut-off whose count is free to vary by token (2% to 12% lower). So the method is **not done** as
Amendment 1 defines it (which needs 64 and 128 on both models). It is reported as it is; the form was frozen
after round 6 and not tuned further.

Beyond KL (details in the later results sections):

- **Loss increase and top-1 agreement** rank the three arms as KL does at every setting.
- **Sparse probing** (113 datasets, three seeds) does not separate the arms: the method is ahead of both
  baselines at 128 a layer with five units on both models (by 0.005 to 0.009 AUC), behind top-k at 64 a layer on
  Qwen3-1.7B (by 0.005 to 0.011), and level elsewhere. At 256 and at 512 a layer on Qwen3-1.7B (two seeds
  each, run to test whether its standing improves with the count) it is not above both baselines in both seeds
  at any probe size: it does not. Every sparse model is within about 0.03 of the unmasked
  model. Probing gives the method no claim of its own.
- **Circuits on MIB's tasks** (Qwen2.5-0.5B, fixed sets of MLP neurons; not comparable with MIB's published
  scores): read as a ranking of neurons, the method's mask is better than both baselines' on IOI and worse than
  top-k's on MCQA; attribution patching beats every mask on both tasks.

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

At 32 and 256 a layer (not worse on average), three seeds:

| Model | Neurons a layer | Top-k | Cut-off | The method | Against top-k, by seed | Mean | Against the cut-off, by seed | Mean |
|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B | 32 | 0.5455 | 0.5135 | 0.4557 | -16.0%, -15.8%, -17.5% | -16.5% | -11.2%, -10.7%, -11.9% | -11.3% |
| Qwen3-0.6B | 256 | 0.2539 | 0.2345 | 0.2252 | -12.8%, -9.6%, -11.5% | -11.3% | -5.1%, -1.9%, -4.9% | -4.0% |
| Qwen3-1.7B | 32 | 0.7188 | 0.6779 | 0.6326 | -11.2%, -11.7%, -13.0% | -12.0% | -6.4%, -7.0%, -6.7% | -6.7% |
| Qwen3-1.7B | 256 | 0.2956 | 0.2664 | 0.2600 | -12.3%, -10.9%, -12.9% | -12.0% | -2.5%, -2.2%, -2.6% | -2.4% |

### Every arm at every setting

Test KL, mean over the seeds run (the seeds in brackets). Trained numbers: what the optimiser updates.

#### Qwen3-0.6B (40,000 contexts)

| Arm | Trained numbers | 32 a layer (1.04%) | 64 a layer (2.08%) | 128 a layer (4.17%) | 256 a layer (8.33%) |
|---|---|---|---|---|---|
| Top-k + trained correction (same count at every token) | 58,748,928 | 0.5455 [42, 0, 1] | 0.4310 [42, 0, 1] | 0.3317 [42, 0, 1] | 0.2539 [42, 0, 1] |
| Cut-off per layer, untrained, kept calibrated + trained correction | 58,748,928 | 0.5135 [42, 0, 1] | 0.4012 [42, 0, 1] | 0.3060 [42, 0, 1] | 0.2345 [42, 0, 1] |
| The method: per-neuron thresholds in the layer's cut-off + trained correction | 58,834,944 | 0.4557 [42, 0, 1] | 0.3632 [42, 0, 1] | 0.2856 [42, 0, 1] | 0.2252 [42, 0, 1] |
| The method with kernel width 0.2 | 58,834,944 | 0.4586 [42] | 0.3618 [42, 0, 1] | 0.2886 [42, 0, 1] | 0.2252 [42] |
| Earlier joint arm (thresholds in each neuron's own scale) | 58,834,944 | 0.4676 [42] | 0.3776 [42, 0, 1] | 0.2985 [42] | 0.2455 [42] |
| Cut-off per layer, calibrated once (count drifts) | 58,748,928 | 0.5307 [42] | 0.4037 [42, 0, 1] | 0.3059 [42, 0, 1] | 0.2402 [42] |
| The method without the correction | 86,016 | not run | 0.9546 [42] | 0.6404 [42] | not run |
| Earlier mask alone | 86,016 | not run | 0.9881 [42] | 0.6769 [42] | not run |
| Top-k alone (nothing trained) | 0 | not run | 2.6327 [42] | 1.4917 [42] | not run |

#### Qwen3-1.7B (20,000 contexts)

| Arm | Trained numbers | 32 a layer (0.52%) | 64 a layer (1.04%) | 128 a layer (2.08%) | 256 a layer (4.17%) |
|---|---|---|---|---|---|
| Top-k + trained correction (same count at every token) | 234,938,368 | 0.7188 [42, 0, 1] | 0.5632 [42, 0, 1] | 0.4093 [42, 0, 1] | 0.2956 [42, 0, 1] |
| Cut-off per layer, untrained, kept calibrated + trained correction | 234,938,368 | 0.6779 [42, 0, 1] | 0.5331 [42, 0, 1] | 0.3727 [42, 0, 1] | 0.2664 [42, 0, 1] |
| The method: per-neuron thresholds in the layer's cut-off + trained correction | 235,110,400 | 0.6326 [42, 0, 1] | 0.4707 [42, 0, 1] | 0.3537 [42, 0, 1] | 0.2600 [42, 0, 1] |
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

### Behaviour with every MLP replaced at once (the first method of `sound-evaluation-methods-2026.md`)

Test rows 41,000 to 43,000 of the OpenWebText token file (510,000 tokens, contexts of 256, the first position dropped), which no arm trained on; every arm trained on KL on other rows of the same text. Mean over three seeds. Per-layer columns are means over the 28 layers on the probe batch (8 contexts; 4 on Qwen3-1.7B), seed 42: reconstruction error is the fraction of variance unexplained of one layer's output with only that layer replaced; the shares are of the norm of what the replaced layer writes.

| Model | Neurons a layer | Arm | KL (nats) | Loss increase (nats) | Top-1 agreement | Measured count a token | Reconstruction error | Share from kept neurons | from the bypass | from the offset |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B | 64 | Top-k + correction | 0.4310 | 0.2371 | 0.667 | 1792 | 0.469 | 0.596 | 0.166 | 0.238 |
| Qwen3-0.6B | 64 | Cut-off + correction | 0.4012 | 0.2073 | 0.673 | 1791 | 0.482 | 0.597 | 0.163 | 0.240 |
| Qwen3-0.6B | 64 | The method | 0.3632 | 0.1684 | 0.689 | 1792 | 0.487 | 0.597 | 0.167 | 0.236 |
| Qwen3-0.6B | 128 | Top-k + correction | 0.3317 | 0.1446 | 0.704 | 3584 | 0.385 | 0.622 | 0.157 | 0.220 |
| Qwen3-0.6B | 128 | Cut-off + correction | 0.3060 | 0.1300 | 0.708 | 3581 | 0.298 | 0.640 | 0.098 | 0.262 |
| Qwen3-0.6B | 128 | The method | 0.2856 | 0.1000 | 0.720 | 3586 | 0.405 | 0.625 | 0.155 | 0.220 |
| Qwen3-1.7B | 64 | Top-k + correction | 0.5632 | 0.2970 | 0.657 | 1792 | 0.468 | 0.654 | 0.097 | 0.249 |
| Qwen3-1.7B | 64 | Cut-off + correction | 0.5331 | 0.2738 | 0.663 | 1794 | 0.521 | 0.652 | 0.101 | 0.247 |
| Qwen3-1.7B | 64 | The method | 0.4707 | 0.2161 | 0.679 | 1793 | 0.422 | 0.647 | 0.067 | 0.285 |
| Qwen3-1.7B | 128 | Top-k + correction | 0.4093 | 0.1691 | 0.702 | 3584 | 0.324 | 0.675 | 0.059 | 0.265 |
| Qwen3-1.7B | 128 | Cut-off + correction | 0.3727 | 0.1362 | 0.710 | 3586 | 0.347 | 0.674 | 0.065 | 0.261 |
| Qwen3-1.7B | 128 | The method | 0.3537 | 0.1158 | 0.718 | 3588 | 0.349 | 0.672 | 0.067 | 0.261 |

The original model's loss on these rows: Qwen3-0.6B 3.5794 nats, Qwen3-1.7B 3.2863 nats.

#### The count needed for a fixed KL (seed 42; interpolated on the logarithm of the count between the four counts run)

| Model | KL target | Top-k + correction | Cut-off + correction | The method |
|---|---|---|---|---|
| Qwen3-0.6B | 0.3 | 167 a layer | 134 a layer | 107 a layer |
| Qwen3-0.6B | 0.4 | 77 a layer | 62 a layer | 46 a layer |
| Qwen3-0.6B | 0.5 | 40 a layer | 34 a layer | outside the counts run |
| Qwen3-1.7B | 0.4 | 132 a layer | 109 a layer | 94 a layer |
| Qwen3-1.7B | 0.5 | 79 a layer | 69 a layer | 56 a layer |
| Qwen3-1.7B | 0.6 | 50 a layer | 43 a layer | 36 a layer |

Not in these tables because no run recorded them: loss recovered (it needs the loss with every MLP ablated, which was not scored), and a second scoring text.

### Sparse probing on the 113 binary datasets (the second method of `sound-evaluation-methods-2026.md`)

`sae-probes`' datasets; units are all MLP neurons of the sparse model at the last token (contexts cut to their last 256 tokens; the benchmark uses up to 1,024); the k units with the largest gap in class means on the training split, an L1 logistic regression on them, test AUC averaged over the datasets. Mean over three seeds, with the lowest and highest seed. The control is the same probe on k units drawn at random (one draw). The unmasked model is the reference with no sparsification. The audit's smallest reliable gap for one seed is 0.004 at k = 1 and 0.008 at k = 5.

#### Qwen3-0.6B

| Neurons a layer | Arm | k = 1 | k = 5 | k = 16 | random, k = 1 | random, k = 5 | random, k = 16 | Seeds |
|---|---|---|---|---|---|---|---|---|
| all | Unmasked model | 0.6531 | 0.7495 | 0.8125 | 0.5583 | 0.6464 | 0.7242 | - |
| 64 | Top-k + correction | 0.6650 (0.6609 to 0.6684) | 0.7396 (0.7376 to 0.7406) | 0.7983 (0.7972 to 0.7994) | 0.5001 (0.5001 to 0.5001) | 0.5159 (0.5153 to 0.5166) | 0.5502 (0.5467 to 0.5543) | 42, 0, 1 |
| 64 | Cut-off + correction | 0.6654 (0.6606 to 0.6703) | 0.7392 (0.7327 to 0.7429) | 0.7993 (0.7979 to 0.8005) | 0.5002 (0.5001 to 0.5002) | 0.5165 (0.5158 to 0.5174) | 0.5545 (0.5491 to 0.5578) | 42, 0, 1 |
| 64 | The method | 0.6682 (0.6677 to 0.6689) | 0.7453 (0.7412 to 0.7503) | 0.7986 (0.7964 to 0.8002) | 0.5006 (0.5001 to 0.5016) | 0.5226 (0.5217 to 0.5239) | 0.5622 (0.5598 to 0.5645) | 42, 0, 1 |
| 128 | Top-k + correction | 0.6639 (0.6589 to 0.6676) | 0.7445 (0.7414 to 0.7472) | 0.8054 (0.8033 to 0.8068) | 0.5002 (0.5001 to 0.5003) | 0.5259 (0.5234 to 0.5274) | 0.5860 (0.5840 to 0.5883) | 42, 0, 1 |
| 128 | Cut-off + correction | 0.6597 (0.6559 to 0.6632) | 0.7439 (0.7429 to 0.7448) | 0.8034 (0.8005 to 0.8063) | 0.5002 (0.5002 to 0.5003) | 0.5237 (0.5231 to 0.5240) | 0.5880 (0.5854 to 0.5915) | 42, 0, 1 |
| 128 | The method | 0.6669 (0.6591 to 0.6709) | 0.7497 (0.7492 to 0.7505) | 0.8058 (0.8029 to 0.8076) | 0.5023 (0.5005 to 0.5034) | 0.5316 (0.5299 to 0.5345) | 0.5954 (0.5918 to 0.5994) | 42, 0, 1 |

The method against each baseline: ahead only if ahead in every seed and by more than 1.6 standard deviations of the seed-to-seed spread of the difference (the rule fixed before the numbers).

| Neurons a layer | k | Against top-k: mean difference, by seed | Reading | Against the cut-off: mean difference, by seed | Reading |
|---|---|---|---|---|---|
| 64 | 1 | +0.0032 (+0.0068, +0.0023, +0.0005) | level | +0.0028 (+0.0023, -0.0022, +0.0083) | level |
| 64 | 5 | +0.0058 (+0.0068, +0.0006, +0.0098) | level | +0.0061 (+0.0118, -0.0017, +0.0083) | level |
| 64 | 16 | +0.0003 (+0.0029, -0.0030, +0.0009) | level | -0.0007 (+0.0023, -0.0031, -0.0013) | level |
| 128 | 1 | +0.0030 (+0.0058, +0.0002, +0.0031) | level | +0.0072 (+0.0111, -0.0040, +0.0147) | level |
| 128 | 5 | +0.0052 (+0.0033, +0.0078, +0.0046) | ahead | +0.0058 (+0.0066, +0.0063, +0.0046) | ahead |
| 128 | 16 | +0.0004 (+0.0016, +0.0036, -0.0039) | level | +0.0024 (+0.0041, +0.0064, -0.0033) | level |

#### Qwen3-1.7B

| Neurons a layer | Arm | k = 1 | k = 5 | k = 16 | random, k = 1 | random, k = 5 | random, k = 16 | Seeds |
|---|---|---|---|---|---|---|---|---|
| all | Unmasked model | 0.6381 | 0.7516 | 0.8319 | 0.5521 | 0.6267 | 0.7150 | - |
| 64 | Top-k + correction | 0.6565 (0.6547 to 0.6578) | 0.7451 (0.7433 to 0.7487) | 0.8076 (0.8065 to 0.8089) | 0.5001 (0.5000 to 0.5002) | 0.5027 (0.5019 to 0.5039) | 0.5212 (0.5205 to 0.5219) | 42, 0, 1 |
| 64 | Cut-off + correction | 0.6527 (0.6502 to 0.6561) | 0.7446 (0.7403 to 0.7513) | 0.8080 (0.8076 to 0.8086) | 0.5001 (0.5001 to 0.5001) | 0.5034 (0.5028 to 0.5042) | 0.5225 (0.5219 to 0.5231) | 42, 0, 1 |
| 64 | The method | 0.6490 (0.6465 to 0.6515) | 0.7339 (0.7303 to 0.7379) | 0.8028 (0.8014 to 0.8037) | 0.5001 (0.5001 to 0.5001) | 0.5026 (0.5022 to 0.5029) | 0.5200 (0.5195 to 0.5207) | 42, 0, 1 |
| 128 | Top-k + correction | 0.6487 (0.6470 to 0.6507) | 0.7387 (0.7375 to 0.7402) | 0.8086 (0.8072 to 0.8095) | 0.5001 (0.5000 to 0.5001) | 0.5045 (0.5038 to 0.5052) | 0.5359 (0.5353 to 0.5367) | 42, 0, 1 |
| 128 | Cut-off + correction | 0.6540 (0.6509 to 0.6564) | 0.7397 (0.7369 to 0.7422) | 0.8095 (0.8085 to 0.8102) | 0.5001 (0.5001 to 0.5002) | 0.5070 (0.5065 to 0.5074) | 0.5424 (0.5409 to 0.5441) | 42, 0, 1 |
| 128 | The method | 0.6549 (0.6525 to 0.6593) | 0.7472 (0.7462 to 0.7489) | 0.8100 (0.8090 to 0.8113) | 0.5005 (0.5001 to 0.5009) | 0.5057 (0.5052 to 0.5062) | 0.5477 (0.5473 to 0.5484) | 42, 0, 1 |

The method against each baseline: ahead only if ahead in every seed and by more than 1.6 standard deviations of the seed-to-seed spread of the difference (the rule fixed before the numbers).

| Neurons a layer | k | Against top-k: mean difference, by seed | Reading | Against the cut-off: mean difference, by seed | Reading |
|---|---|---|---|---|---|
| 64 | 1 | -0.0076 (-0.0032, -0.0089, -0.0105) | behind | -0.0038 (-0.0005, -0.0013, -0.0096) | level |
| 64 | 5 | -0.0112 (-0.0130, -0.0097, -0.0108) | behind | -0.0107 (-0.0100, -0.0178, -0.0043) | level |
| 64 | 16 | -0.0048 (-0.0037, -0.0056, -0.0051) | behind | -0.0052 (-0.0038, -0.0053, -0.0063) | behind |
| 128 | 1 | +0.0062 (+0.0123, +0.0041, +0.0022) | level | +0.0009 (+0.0085, -0.0039, -0.0019) | level |
| 128 | 5 | +0.0085 (+0.0089, +0.0107, +0.0060) | ahead | +0.0075 (+0.0095, +0.0089, +0.0040) | ahead |
| 128 | 16 | +0.0014 (+0.0003, +0.0018, +0.0021) | level | +0.0005 (-0.0000, +0.0004, +0.0011) | level |

### Does the method probe better with more neurons kept? Qwen3-1.7B at 256 and 512 a layer

Seeds 0 and 1 (two seeds: the three-seed rule cannot be applied). 512 a layer is 8.33% of a layer; every arm is at 3e-5 there, not tuned. "Better" was fixed before the numbers: the method above both baselines in both seeds at k = 5, or at two of the three k. Mean test AUC over the 113 datasets, the two seeds in brackets; test KL beside it.

| Neurons a layer | Arm | k = 1 | k = 5 | k = 16 | Test KL |
|---|---|---|---|---|---|
| 256 | Top-k + correction | 0.6553 (0.6580, 0.6527) | 0.7526 (0.7536, 0.7516) | 0.8180 (0.8174, 0.8186) | 0.2955 (0.2934, 0.2976) |
| 256 | Cut-off + correction | 0.6551 (0.6520, 0.6582) | 0.7539 (0.7538, 0.7539) | 0.8225 (0.8205, 0.8245) | 0.2667 (0.2670, 0.2663) |
| 256 | The method | 0.6582 (0.6611, 0.6554) | 0.7539 (0.7557, 0.7521) | 0.8226 (0.8225, 0.8226) | 0.2603 (0.2613, 0.2593) |
| 512 | Top-k + correction | 0.6596 (0.6591, 0.6601) | 0.7582 (0.7592, 0.7573) | 0.8254 (0.8242, 0.8266) | 0.2181 (0.2181, 0.2180) |
| 512 | Cut-off + correction | 0.6571 (0.6575, 0.6567) | 0.7580 (0.7542, 0.7618) | 0.8289 (0.8279, 0.8299) | 0.1974 (0.1944, 0.2003) |
| 512 | The method | 0.6602 (0.6640, 0.6564) | 0.7580 (0.7564, 0.7596) | 0.8279 (0.8270, 0.8288) | 0.1937 (0.1929, 0.1944) |

| Neurons a layer | k | The method less top-k (seed 0, seed 1) | Less the cut-off (seed 0, seed 1) | Above both in both seeds |
|---|---|---|---|---|
| 256 | 1 | +0.0031, +0.0027 | +0.0091, -0.0028 | no |
| 256 | 5 | +0.0021, +0.0005 | +0.0019, -0.0018 | no |
| 256 | 16 | +0.0051, +0.0040 | +0.0020, -0.0018 | no |
| 512 | 1 | +0.0049, -0.0037 | +0.0065, -0.0003 | no |
| 512 | 5 | -0.0028, +0.0024 | +0.0022, -0.0021 | no |
| 512 | 16 | +0.0028, +0.0021 | -0.0009, -0.0012 | no |

Not better at 256 and not better at 512: at neither count is the method above both baselines in both seeds at any k.

### Circuit faithfulness on MIB's tasks, Qwen2.5-0.5B, circuits of MLP hidden neurons (the third method)

MIB's data, metric (logit of the clean answer less the counterfactual's answer at the last token), ablation (outside the circuit, the activation on the counterfactual prompt at every position), ten sizes and areas, on its public test split; rankings made on its training rows only. **Not comparable with MIB's published scores:** a circuit here is one fixed set of MLP hidden neurons (116,736 in all, attention never ablated, a size is a share of MLP neurons), where MIB's circuits are edges between attention heads and MLPs. CPR: area under the faithfulness curve, read from the ranking by signed score (higher is better). CMD: area between the curve and 1, from the ranking by absolute score (lower is better; 0 is a circuit that restores the model's behaviour exactly at every size). A mask's ranking is how often it keeps a neuron on the task's clean prompts.

#### Indirect object identification (1000 test examples; rankings from 1000 training examples)

| Ranking of the MLP neurons | CPR | CMD | Faithfulness at 1% | at 10% | at 50% | Seeds |
|---|---|---|---|---|---|---|
| Attribution on MLP neurons | 1.591 | 0.169 | 0.061 | 0.522 | 0.921 | - |
| Attribution, integrated gradients (5 steps) on MLP neurons | 1.449 | 0.111 | 0.123 | 0.763 | 0.957 | - |
| Activation gap between clean and counterfactual | 0.455 | 0.544 | 0.004 | 0.081 | 0.441 | - |
| The method's mask, 64 a layer | 0.728 (0.716 to 0.746) | 0.271 (0.253 to 0.283) | 0.041 (0.037 to 0.044) | 0.346 (0.329 to 0.371) | 0.823 (0.802 to 0.850) | 42, 0, 1 |
| The cut-off baseline's mask, 64 a layer | 0.693 (0.690 to 0.696) | 0.306 (0.303 to 0.309) | 0.022 (0.022 to 0.022) | 0.214 (0.193 to 0.246) | 0.796 (0.787 to 0.812) | 42, 0, 1 |
| Top-k's mask, 64 a layer | 0.632 (0.624 to 0.642) | 0.367 (0.357 to 0.375) | 0.008 (0.008 to 0.009) | 0.090 (0.089 to 0.091) | 0.779 (0.767 to 0.794) | 42, 0, 1 |
| The method's mask, 128 a layer | 0.722 | 0.277 | 0.022 | 0.308 | 0.828 | 42 |
| The cut-off baseline's mask, 128 a layer | 0.692 | 0.307 | 0.008 | 0.202 | 0.835 | 42 |
| Top-k's mask, 128 a layer | 0.631 | 0.368 | 0.010 | 0.080 | 0.820 | 42 |
| Random order | 0.372 (0.354 to 0.389) | 0.627 (0.610 to 0.645) | 0.004 (0.002 to 0.006) | 0.039 (0.030 to 0.052) | 0.249 (0.215 to 0.279) | 3 orders |

The method's mask at 64 a layer, by the rule fixed before the numbers; against the cut-off baseline's mask: CMD differences by seed -0.023, -0.026, -0.057: better (lower CMD on all three seeds); against top-k's mask: CMD differences by seed -0.074, -0.091, -0.122: better (lower CMD on all three seeds).

#### Multiple-choice question answering (50 test examples; rankings from 110 training examples)

| Ranking of the MLP neurons | CPR | CMD | Faithfulness at 1% | at 10% | at 50% | Seeds |
|---|---|---|---|---|---|---|
| Attribution on MLP neurons | 2.579 | 0.220 | 0.509 | 0.587 | 0.796 | - |
| Attribution, integrated gradients (5 steps) on MLP neurons | 1.758 | 0.171 | 0.532 | 0.696 | 0.813 | - |
| Activation gap between clean and counterfactual | 0.697 | 0.302 | 0.196 | 0.377 | 0.759 | - |
| The method's mask, 64 a layer | 0.578 (0.538 to 0.618) | 0.421 (0.381 to 0.461) | 0.077 (0.072 to 0.086) | 0.305 (0.277 to 0.333) | 0.538 (0.437 to 0.638) | 42, 0, 1 |
| The cut-off baseline's mask, 64 a layer | 0.633 (0.612 to 0.646) | 0.366 (0.353 to 0.387) | 0.039 (0.038 to 0.041) | 0.324 (0.246 to 0.421) | 0.663 (0.646 to 0.692) | 42, 0, 1 |
| Top-k's mask, 64 a layer | 0.653 (0.625 to 0.682) | 0.346 (0.317 to 0.374) | 0.037 (0.033 to 0.044) | 0.330 (0.301 to 0.363) | 0.706 (0.670 to 0.742) | 42, 0, 1 |
| The method's mask, 128 a layer | 0.550 | 0.449 | 0.031 | 0.333 | 0.445 | 42 |
| The cut-off baseline's mask, 128 a layer | 0.638 | 0.361 | 0.016 | 0.286 | 0.696 | 42 |
| Top-k's mask, 128 a layer | 0.658 | 0.341 | 0.031 | 0.230 | 0.698 | 42 |
| Random order | 0.380 (0.318 to 0.424) | 0.619 (0.575 to 0.681) | -0.000 (-0.002 to 0.003) | 0.027 (0.020 to 0.040) | 0.289 (0.137 to 0.405) | 3 orders |

The method's mask at 64 a layer, by the rule fixed before the numbers; against the cut-off baseline's mask: CMD differences by seed +0.065, +0.108, -0.006: not separated; against top-k's mask: CMD differences by seed +0.047, +0.115, +0.064: worse (higher CMD on all three seeds).

### Qwen2.5-0.5B: the three arms as trained for the circuit evaluation (test KL; no rate tuned on this model)

| Neurons a layer | Seed | Top-k + correction | Cut-off + correction | The method | Against top-k | Against the cut-off |
|---|---|---|---|---|---|---|
| 64 | 42 | 0.6965 | 0.6430 | 0.5699 | -18.2% | -11.4% |
| 64 | 0 | 0.6773 | 0.6515 | 0.5729 | -15.4% | -12.1% |
| 64 | 1 | 0.7029 | 0.6384 | 0.5952 | -15.3% | -6.8% |
| 128 | 42 | 0.5160 | 0.4922 | 0.4426 | -14.2% | -10.1% |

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
  three-seed results are read on that model; single-seed cells (the ablation, the long runs) are
  indications.
- **32 and 256 a layer** now have three seeds of every arm on both models (added 30 Nov). The method is lower
  than both baselines in every seed: 11% to 17% below top-k and 2% to 11% below the cut-off baseline. "Not worse
  on average" holds. At 32 a layer on Qwen3-0.6B it also passes the 15% rule against top-k (16.5%, every seed).
  At 256 a layer the trained thresholds add little over the cut-off baseline (4.0% and 2.4%).
- **The best form with the same count at every token** was only developed on Qwen3-0.6B at 64 a layer (round 3):
  a learned split of K across layers with a trained scale per neuron, started from a trained baseline, is 6.1%
  below that baseline continued for the same tokens. Nothing with an exact count came near the method.
- **30% of a layer**, kept as one reference cell by Amendment 1, was run in rounds 1 and 2 only (old text, the
  earlier joint arm: 27.8% below top-k) and not with the frozen form.
- **The long runs' third arm.** The cut-off baseline at 160,000 contexts was run on Qwen3-0.6B only.
- **Postmortems.** Sections 1 to 6 were written from validation numbers before the test KL was read, except
  where a postmortem says otherwise (part B's first wave and the six seeds of the method on Qwen3-1.7B, where
  both were printed together; nothing was chosen on test). The 100-step check runs have no postmortem.
- **Sparse probing** uses contexts cut to their last 256 tokens (the benchmark uses up to 1,024) and all MLP
  neurons of all layers pooled. Its random-unit control is weak for a sparse model: a neuron drawn at random is
  usually switched off by the mask, so the control sits at chance (0.50 with one unit) where the unmasked model's
  is 0.55 to 0.56.
- **The circuit evaluation** follows MIB's protocol but not its units: a circuit is a fixed set of MLP hidden
  neurons with attention intact, so no score here belongs in MIB's table. A mask is turned into a ranking by how
  often it keeps a neuron on the task's prompts, which is an adaptation: the masks choose neurons per token and
  were trained on general text with a correction that the circuit scoring does not use. MCQA has 50 test
  examples. The three arms on Qwen2.5-0.5B were trained with no tuning. Our loading of the data and the metric
  were checked against MIB's own loader (identical examples; identical baseline logit difference).
- **256 and 512 a layer for probing** rest on two seeds (0 and 1). The 512 runs were trained only to be probed,
  at an untuned rate, and have a log entry but no digest or postmortem. On KL they continue the pattern: the
  method is 11.2% below top-k and 1.9% below the cut-off baseline at 512.
- **Checkpoints.** The first runs at 64 and 128 a layer were collected without their weights. They were run
  again with checkpoints kept; all 33 repeats reproduce their first runs to every stored digit.
- **Mistakes of mine that cost money (about $12 in all):** uncommitted edits during a launch twice left a
  replacement machine idle; the first launch of the calibrated cut-off failed on every machine because its unit
  test never differentiated; collecting without checkpoints made the repeats necessary ($27); and in the probing
  launch a flag swallowed two machines' run lists and a wait loop matched its own command line.

## Cost

| Part | Cost |
|---|---|
| Before the cap was set (27 Nov) | $11.32 |
| The loop under its $200 cap, to the first closing (28 to 29 Nov) | $152.37 |
| Seeds 0 and 1 at 32 and 256 a layer (29 to 30 Nov) | $17.57 |
| The runs at 64 and 128 again, with checkpoints kept (30 Nov) | $27.12 |
| Sparse probing of 36 models and two unmasked ones | $11.30 |
| Qwen2.5-0.5B: three arms trained, circuits scored, the check against MIB's loader | $4.67 |
| Probing at 256 a layer; training and probing at 512 a layer (30 Nov to 1 Dec) | $9.90 |
| Late charges and machines dropped before use | $0.34 |
| **Total** | **$234.59** |

The account held $275.72 when the cap was set and holds $52.45 now. The floor was lowered to $56 by the lead author on 30 Nov and passed, at the lead author's request, for the 512 run. About $8.50 of the total was lost to my mistakes and to machines that failed.
All machines are destroyed; the account lists none.

