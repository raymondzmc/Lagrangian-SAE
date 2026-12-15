# Lagrangian Neural Mask: consolidated results

12 December 2026. For supervisors. Every setting on all four models now has three seeds. The Qwen3-8B and Qwen3-14B numbers were read directly from the run files of the cluster job, which finished on 11 December; they have not yet been regenerated through the report's own table scripts.

The same document with its three figures (the method diagram, the differences from top-k, the Pareto curves) is at https://claude.ai/artifact/NEeBqc9G6Bss6UqPXDMRbT. Earlier reports are in `reports/archive/`.

## Summary

- We learn which MLP neurons of a language model to keep at each token, under a budget on their number, together with a small linear correction. The aim is a sparse version of the model that uses its own neurons as the units of analysis and stays close to the original.
- Measured by KL divergence from the original model, the method is lower than both of its two matched baselines (top-k and the tracked cut-off, each with the same correction) in every seed, at every setting, on four models (Qwen3-0.6B, 1.7B, 8B and 14B). On three-seed means it is 8% to 17% below top-k and 1% to 12% below an untrained per-layer cut-off.
- Public dictionaries trained on reconstruction are far from this regime when every layer is replaced (8.6 and 11.7 nats against 0.46 to 0.72 for our arms).
- **One published baseline beats the method in one place.** On Qwen3-8B, top-k with every weight of the model trained (M1) has a lower KL than the method at 128 and 256 neurons a layer, in all three seeds (the method is 2.3% and 9.2% higher); it trains 8.2 billion numbers against 1.2 billion and changes the model's weights. On Qwen3-0.6B, Qwen3-1.7B and at 32 and 64 on Qwen3-8B the method is lower than every baseline in every seed. See "Published baselines on Qwen3-1.7B and Qwen3-8B".
- Four published baselines were added on Qwen3-0.6B on 14 December (all weights trained under top-k; a rank-1 term on the correction; a percentile-band mask; released cross-layer transcoders). None is below the method in KL at any budget or seed; the section "Published baselines on Qwen3-0.6B" has the tables.
- On downstream tasks the picture is weak. At an equal number of neurons the method is usually ahead, but on the two small models the advantage disappears once KL is matched. We do not yet have a task that shows a benefit beyond what the lower KL already explains, and we need one.

## Motivation

Most interpretability pipelines replace a model's activations with a learned dictionary (a sparse autoencoder or a transcoder). The dictionary is sparse, but its features are not the units the model computes with, and the replacement leaves an error. An alternative keeps the model's own MLP neurons and makes them sparse: at each token only a few neurons per layer are kept, and a small trained linear correction stands in for the rest (Shabalin and Piotrowski).

The standard selection rule there is top-k. It keeps the same number of neurons at every token and in every layer, and it ranks them by magnitude alone. Our question is whether the selection can be learned under an explicit budget, so that the sparse model stays closer to the original at the same number of neurons.

## Method

For one MLP layer: the input x gives dense, signed activations a. The learned mask keeps neuron i when |a_i − mean_i| > θ_i × cut-off, where the cut-off is the layer's magnitude cut-off. The layer's sparse output, together with a bypass from the input, goes through a trained linear correction to give the output ŷ. The model's own weights stay frozen.

- Each neuron has a threshold on how far its activation is from its mean. The threshold is expressed in units of its layer's magnitude cut-off and starts at 1, so training begins from a magnitude ranking. A dropped neuron is set to its mean.
- The thresholds are trained together with a linear correction on every layer (a re-mixing matrix, a bypass from the layer's input and an offset). The loss is the KL divergence between the original model's next-token distribution and the sparse model's, with every MLP sparsified in the same pass.
- A Lagrange multiplier, updated by dual ascent, holds the mean number of kept neurons at the budget K. The budget is met on average over tokens.
- On Qwen3-8B and Qwen3-14B two additions were needed for stable training: each layer's cut-off follows the batch, and every arm's gradient norm is clipped. The three-seed results on the two small models predate both.

The two baselines receive the same correction and the same learning-rate tuning. Top-k keeps exactly K neurons at every token. The tracked cut-off keeps every neuron above an untrained per-layer cut-off, so its count varies by token as the method's does. All arms are scored on held-out text with the count set to exactly K.

## KL against the two baselines

Test KL in nats, mean of three seeds at every setting. Differences are means of the per-seed differences.

| Model | Neurons per layer | Top-k | Tracked cut-off | Method | Method vs top-k | Method vs cut-off |
|---|---|---|---|---|---|---|
| Qwen3-0.6B | 32 | 0.5455 | 0.5135 | 0.4557 | -16.5% | -11.3% |
| Qwen3-0.6B | 64 | 0.4310 | 0.4012 | 0.3632 | -15.7% | -9.5% |
| Qwen3-0.6B | 128 | 0.3317 | 0.3060 | 0.2856 | -13.9% | -6.7% |
| Qwen3-0.6B | 256 | 0.2539 | 0.2345 | 0.2252 | -11.3% | -4.0% |
| Qwen3-1.7B | 32 | 0.7188 | 0.6779 | 0.6326 | -12.0% | -6.7% |
| Qwen3-1.7B | 64 | 0.5632 | 0.5331 | 0.4707 | -16.4% | -11.7% |
| Qwen3-1.7B | 128 | 0.4093 | 0.3727 | 0.3537 | -13.6% | -5.1% |
| Qwen3-1.7B | 256 | 0.2956 | 0.2664 | 0.2600 | -12.0% | -2.4% |
| Qwen3-8B | 32 | 0.8803 | 0.8362 | 0.7725 | -12.2% | -7.6% |
| Qwen3-8B | 64 | 0.7228 | 0.6845 | 0.6440 | -10.9% | -5.9% |
| Qwen3-8B | 128 | 0.5939 | 0.5610 | 0.5416 | -8.8% | -3.5% |
| Qwen3-8B | 256 | 0.4911 | 0.4600 | 0.4539 | -7.6% | -1.3% |
| Qwen3-14B | 32 | 0.9056 | 0.8609 | 0.7883 | -12.9% | -8.4% |
| Qwen3-14B | 64 | 0.7397 | 0.7099 | 0.6386 | -13.7% | -10.0% |
| Qwen3-14B | 128 | 0.5879 | 0.5583 | 0.5193 | -11.7% | -7.0% |
| Qwen3-14B | 256 | 0.4689 | 0.4396 | 0.4238 | -9.6% | -3.6% |

- The method is lower than both baselines in every seed at all sixteen settings. The thinnest margin is at 256 neurons on Qwen3-8B, where it is 1.3% to 1.4% below the tracked cut-off in each of the three seeds.
- Read at fixed KL on the two small models, it matches tuned top-k with 0.60 to 0.72 times the neurons.
- The tracked cut-off, which trains no selection, is already 5% to 10% below top-k on the small models and 4% to 6% on the large ones. About half of the method's lead over top-k therefore comes from letting the count vary by token, and the learned thresholds supply the rest.
- We set ourselves a bar of "lower in every seed and at least 15% lower on the mean". Against top-k it is met at three of the eight small-model settings and at none of the large-model ones. Against the tracked cut-off it is met nowhere.
- The mask arms meet the budget on average over tokens and top-k meets it at every token, so the "equal count" comparison is between different constraints.
- No arm had converged at the training budget used.

Read as a Pareto curve (KL against neurons per layer), the method reaches the KL of top-k at 128 neurons with about two thirds of the neurons. These counts are interpolated on log scales between the budgets run, from the three-seed means above.

| Model | Neurons the method needs to match top-k at 128 | Share of 128 |
|---|---|---|
| Qwen3-0.6B | 83 | 0.65 |
| Qwen3-1.7B | 90 | 0.70 |
| Qwen3-8B | 89 | 0.69 |
| Qwen3-14B | 84 | 0.66 |

The Qwen3-8B and Qwen3-14B runs came from the co-author's cluster (72 of 72 runs finished, none failed).

## Published baselines on Qwen3-0.6B

14 December 2026. Four baselines from published work on the neuron basis, run on Qwen3-0.6B only, so that the lead author can choose which to carry to the other models. The task is `plans/2026-12-13-published-baselines.md`; its state file beside it holds the predictions written before any run. The tables in this section are written by `scripts/published_tables.py` from the run files.

- **No baseline is below the method in test KL**, at any of the four budgets or in any seed. On benchmarks it is not ahead everywhere: at 256 a layer, on the two seeds both were scored on, M1 is ahead of the method on ARC-Easy (1.8 points) and MMLU (2.2 points), as top-k + trained correction already was there (1.4 and 0.3 points).
- **M2 (the rank-1 term) is top-k + trained correction again.** Its three-seed means are within 0.6% of that arm's at every budget (0.5437, 0.4333, 0.3306, 0.2544 against 0.5455, 0.4310, 0.3317, 0.2539). The method's lead over it is its lead over top-k: 16.2%, 16.2%, 13.6% and 11.5%.
- **M1 (every weight trained) ends near top-k + trained correction**, with thirteen times the trained numbers: 0.5857, 0.4459, 0.3331, 0.2443 on three seeds, which is 7.4% and 3.5% above that arm at 32 and 64, level with it at 128, and 3.8% below it at 256. The method is 22.2%, 18.5%, 14.3% and 7.8% below M1, in every seed.
- **M3 as published is worse than top-k alone** at every budget (5.43, 4.75, 3.44, 1.73 nats against 3.85, 2.63, 1.49, 0.80). The implementation behaves as its source describes where the source uses it: at the P25 to P75 band it costs 0.12 nats. With our trained correction it is 0.6121, 0.4779, 0.3859, 0.2927 (seed 42), 12% to 17% above top-k + trained correction of the same seed and 31% to 37% above the method.
- **R1 (released cross-layer transcoders) is 3.44 nats** on its own checkpoint with every MLP replaced and no error term (5.20 with a leading BOS), with benchmark accuracy near chance. A reference row only.
- By the existing rule (lower in every seed and at least 15% lower on the mean) the method beats M1 and M2 at 32 and 64 a layer. At 128 and 256 it is lower in every seed and under the 15% line, as it is against top-k + trained correction.

### What was run

| | Baseline | Source | Label on its rows | Runs |
|---|---|---|---|---|
| M1 | Top-k with every weight of the model trained on the KL from a frozen copy | Goodfire report, "Fine-tuning for performance recovery" (the distillation stage) | weights trained | three seeds at each budget (seeds 0 and 1 at 32 and 256 were added in stage E, because M1 came close) |
| M2 | Top-k + trained correction with the rank-1 term | Shabalin and Piotrowski, appendix A.1, "recon+skip+rank1" | our reading of the rank-1 form | three seeds at each budget |
| M3 (P) | Percentile-band mask, nothing trained | Goodfire report, sparsity section | as published | seed 42 at each budget |
| M3 (C) | The same mask with our trained correction | the pairing is ours | + trained correction (our pairing) | seed 42 at each budget (not close, so no more seeds) |
| R1 | Cross-layer transcoders as released, every MLP replaced, no error term | BluelightAI, `bluelightai/clt-qwen3-0.6b-base-20k` | reference: different checkpoint, count not matched | scored without and with a leading BOS |

Every trained arm read the same 40,000 contexts once, 8 contexts an update (5,000 updates, 10.2M tokens), in the order of the reported run of the same seed. Nothing about the method, its configs or the scoring routine was changed.

<!-- generated by scripts/published_tables.py main: start -->
### Test KL and benchmark scores, by budget

Mean over the seeds run; a bracket names the seeds when they are not all three (42, 0, 1). KL, loss increase and top-1 agreement: 2,000 test contexts at exactly K. ARC-Easy, HellaSwag, MMLU: accuracy. IOI, MCQA: the logit difference kept, as a share of the unmodified model's.

**32 neurons a layer**

| Arm | What it is | Trained numbers | Test KL | Loss increase | Top-1 agreement | ARC-Easy | HellaSwag | MMLU | IOI | MCQA |
|---|---|---|---|---|---|---|---|---|---|---|
| Top-k alone | nothing trained | 0 | 3.8514 [42] | 3.4911 [42] | 0.179 [42] | 0.315 [42] | 0.270 [42] | 0.219 [42] | -0.013 [42] | 0.407 [42] |
| Top-k + trained correction | re-mixing + bypass; tuned | 58,748,928 | 0.5455 | 0.3438 | 0.630 | 0.482 [0, 1] | 0.338 [0, 1] | 0.267 [0, 1] | 0.920 [0, 1] | 0.093 [0, 1] |
| M2: top-k + trained correction with the rank-1 term | our reading of the rank-1 form | 58,978,304 | 0.5437 | 0.3411 | 0.631 | 0.480 | 0.337 | 0.282 | 0.894 | 0.620 |
| M3 (P): percentile-band mask | as published | 0 | 5.4296 [42] | 5.0124 [42] | 0.087 [42] | 0.306 [42] | 0.272 [42] | 0.227 [42] | -0.041 [42] | 0.160 [42] |
| M3 (C): percentile-band mask | + trained correction (our pairing) | 58,748,928 | 0.6121 [42] | 0.4167 [42] | 0.610 [42] | 0.479 [42] | 0.345 [42] | 0.235 [42] | 0.798 [42] | 0.824 [42] |
| M1: top-k + KL distillation of the weights | weights trained | 751,984,000 | 0.5857 | 0.3795 | 0.619 | 0.475 | 0.347 | 0.272 | 0.894 | 0.486 |
| The method |  | 58,834,944 | 0.4557 | 0.2536 | 0.657 | 0.495 [0, 1] | 0.360 [0, 1] | 0.286 [0, 1] | 0.897 [0, 1] | 0.181 [0, 1] |
| Unmodified model |  | 0 | 0 | 0 | 1 | 0.609 | 0.478 | 0.400 | 1 | 1 |

**64 neurons a layer**

| Arm | What it is | Trained numbers | Test KL | Loss increase | Top-1 agreement | ARC-Easy | HellaSwag | MMLU | IOI | MCQA |
|---|---|---|---|---|---|---|---|---|---|---|
| Top-k alone | nothing trained | 0 | 2.6327 [42] | 2.3455 [42] | 0.284 [42] | 0.341 [42] | 0.268 [42] | 0.223 [42] | 0.011 [42] | 0.459 [42] |
| Top-k + trained correction | re-mixing + bypass; tuned | 58,748,928 | 0.4310 | 0.2371 | 0.667 | 0.509 | 0.371 | 0.301 | 0.896 | 0.759 |
| M2: top-k + trained correction with the rank-1 term | our reading of the rank-1 form | 58,978,304 | 0.4333 | 0.2377 | 0.666 | 0.501 | 0.363 | 0.303 | 0.945 | 0.441 |
| M3 (P): percentile-band mask | as published | 0 | 4.7456 [42] | 4.3590 [42] | 0.123 [42] | 0.330 [42] | 0.294 [42] | 0.222 [42] | -0.003 [42] | -0.198 [42] |
| M3 (C): percentile-band mask | + trained correction (our pairing) | 58,748,928 | 0.4779 [42] | 0.2857 [42] | 0.651 [42] | 0.523 [42] | 0.364 [42] | 0.268 [42] | 0.807 [42] | 1.078 [42] |
| M1: top-k + KL distillation of the weights | weights trained | 751,984,000 | 0.4459 | 0.2462 | 0.661 | 0.513 | 0.378 | 0.293 | 0.898 | 0.621 |
| The method |  | 58,834,944 | 0.3632 | 0.1684 | 0.689 | 0.528 | 0.379 | 0.303 | 0.888 | 0.335 |
| Unmodified model |  | 0 | 0 | 0 | 1 | 0.609 | 0.478 | 0.400 | 1 | 1 |

**128 neurons a layer**

| Arm | What it is | Trained numbers | Test KL | Loss increase | Top-1 agreement | ARC-Easy | HellaSwag | MMLU | IOI | MCQA |
|---|---|---|---|---|---|---|---|---|---|---|
| Top-k alone | nothing trained | 0 | 1.4917 [42] | 1.2607 [42] | 0.420 [42] | 0.408 [42] | 0.317 [42] | 0.226 [42] | 0.147 [42] | -0.166 [42] |
| Top-k + trained correction | re-mixing + bypass; tuned | 58,748,928 | 0.3317 | 0.1446 | 0.704 | 0.537 | 0.400 | 0.295 | 0.951 | 0.600 |
| M2: top-k + trained correction with the rank-1 term | our reading of the rank-1 form | 58,978,304 | 0.3306 | 0.1439 | 0.704 | 0.537 | 0.395 | 0.304 | 0.927 | 0.891 |
| M3 (P): percentile-band mask | as published | 0 | 3.4381 [42] | 3.1235 [42] | 0.218 [42] | 0.376 [42] | 0.305 [42] | 0.220 [42] | 0.042 [42] | -0.336 [42] |
| M3 (C): percentile-band mask | + trained correction (our pairing) | 58,748,928 | 0.3859 [42] | 0.2008 [42] | 0.682 [42] | 0.529 [42] | 0.391 [42] | 0.284 [42] | 0.857 [42] | 0.191 [42] |
| M1: top-k + KL distillation of the weights | weights trained | 751,984,000 | 0.3331 | 0.1438 | 0.702 | 0.543 | 0.407 | 0.338 | 0.950 | 0.673 |
| The method |  | 58,834,944 | 0.2856 | 0.1000 | 0.720 | 0.564 | 0.409 | 0.341 | 0.952 | 0.619 |
| Unmodified model |  | 0 | 0 | 0 | 1 | 0.609 | 0.478 | 0.400 | 1 | 1 |

**256 neurons a layer**

| Arm | What it is | Trained numbers | Test KL | Loss increase | Top-1 agreement | ARC-Easy | HellaSwag | MMLU | IOI | MCQA |
|---|---|---|---|---|---|---|---|---|---|---|
| Top-k alone | nothing trained | 0 | 0.7997 [42] | 0.6074 [42] | 0.552 [42] | 0.487 [42] | 0.372 [42] | 0.243 [42] | 0.378 [42] | -0.520 [42] |
| Top-k + trained correction | re-mixing + bypass; tuned | 58,748,928 | 0.2539 | 0.0779 | 0.737 | 0.577 [0, 1] | 0.424 [0, 1] | 0.344 [0, 1] | 0.962 [0, 1] | 0.902 [0, 1] |
| M2: top-k + trained correction with the rank-1 term | our reading of the rank-1 form | 58,978,304 | 0.2544 | 0.0772 | 0.737 | 0.571 | 0.410 | 0.355 | 0.954 | 0.725 |
| M3 (P): percentile-band mask | as published | 0 | 1.7312 [42] | 1.5132 [42] | 0.406 [42] | 0.462 [42] | 0.348 [42] | 0.223 [42] | 0.111 [42] | 0.161 [42] |
| M3 (C): percentile-band mask | + trained correction (our pairing) | 58,748,928 | 0.2927 [42] | 0.1194 [42] | 0.719 [42] | 0.566 [42] | 0.415 [42] | 0.341 [42] | 0.995 [42] | 0.290 [42] |
| M1: top-k + KL distillation of the weights | weights trained | 751,984,000 | 0.2443 | 0.0702 | 0.741 | 0.578 | 0.425 | 0.369 | 0.884 | 0.916 |
| The method |  | 58,834,944 | 0.2252 | 0.0523 | 0.750 | 0.564 [0, 1] | 0.425 [0, 1] | 0.341 [0, 1] | 0.962 [0, 1] | 0.916 [0, 1] |
| Unmodified model |  | 0 | 0 | 0 | 1 | 0.609 | 0.478 | 0.400 | 1 | 1 |
<!-- generated by scripts/published_tables.py main: end -->

<!-- generated by scripts/published_tables.py against: start -->
### The method against each baseline

For an arm with three seeds: the method's difference in each seed (method less arm, over the arm), their mean, and the reading by the existing rule (lower in every seed and at least 15% lower on the mean = "beats"; otherwise the signed difference and no claim). For an arm with one seed: seed 42 against seed 42, no reading. Noise: 1.4% for one run, 2.9% for a three-seed mean.

| Neurons a layer | Arm | Seeds | Arm, test KL | The method | Difference by seed | Mean of the differences | Reading |
|---|---|---|---|---|---|---|---|
| 32 | Top-k alone | 42 | 3.8514 | 0.4544 | -88.2% | -88.2% | one seed |
| 32 | Top-k + trained correction | 42, 0, 1 | 0.5455 | 0.4557 | -16.0%, -15.8%, -17.5% | -16.5% | beats |
| 32 | M2: top-k + trained correction with the rank-1 term | 42, 0, 1 | 0.5437 | 0.4557 | -16.3%, -15.6%, -16.7% | -16.2% | beats |
| 32 | M3 (P): percentile-band mask | 42 | 5.4296 | 0.4544 | -91.6% | -91.6% | one seed |
| 32 | M3 (C): percentile-band mask | 42 | 0.6121 | 0.4544 | -25.8% | -25.8% | one seed |
| 32 | M1: top-k + KL distillation of the weights | 42, 0, 1 | 0.5857 | 0.4557 | -21.1%, -24.0%, -21.4% | -22.2% | beats |
| 64 | Top-k alone | 42 | 2.6327 | 0.3573 | -86.4% | -86.4% | one seed |
| 64 | Top-k + trained correction | 42, 0, 1 | 0.4310 | 0.3632 | -16.6%, -13.6%, -17.0% | -15.7% | beats |
| 64 | M2: top-k + trained correction with the rank-1 term | 42, 0, 1 | 0.4333 | 0.3632 | -18.7%, -13.3%, -16.5% | -16.2% | beats |
| 64 | M3 (P): percentile-band mask | 42 | 4.7456 | 0.3573 | -92.5% | -92.5% | one seed |
| 64 | M3 (C): percentile-band mask | 42 | 0.4779 | 0.3573 | -25.2% | -25.2% | one seed |
| 64 | M1: top-k + KL distillation of the weights | 42, 0, 1 | 0.4459 | 0.3632 | -19.8%, -16.4%, -19.4% | -18.5% | beats |
| 128 | Top-k alone | 42 | 1.4917 | 0.2823 | -81.1% | -81.1% | one seed |
| 128 | Top-k + trained correction | 42, 0, 1 | 0.3317 | 0.2856 | -14.6%, -13.7%, -13.4% | -13.9% | no claim |
| 128 | M2: top-k + trained correction with the rank-1 term | 42, 0, 1 | 0.3306 | 0.2856 | -13.5%, -13.8%, -13.6% | -13.6% | no claim |
| 128 | M3 (P): percentile-band mask | 42 | 3.4381 | 0.2823 | -91.8% | -91.8% | one seed |
| 128 | M3 (C): percentile-band mask | 42 | 0.3859 | 0.2823 | -26.8% | -26.8% | one seed |
| 128 | M1: top-k + KL distillation of the weights | 42, 0, 1 | 0.3331 | 0.2856 | -15.1%, -13.2%, -14.5% | -14.3% | no claim |
| 256 | Top-k alone | 42 | 0.7997 | 0.2236 | -72.0% | -72.0% | one seed |
| 256 | Top-k + trained correction | 42, 0, 1 | 0.2539 | 0.2252 | -12.8%, -9.6%, -11.5% | -11.3% | no claim |
| 256 | M2: top-k + trained correction with the rank-1 term | 42, 0, 1 | 0.2544 | 0.2252 | -11.1%, -13.2%, -10.2% | -11.5% | no claim |
| 256 | M3 (P): percentile-band mask | 42 | 1.7312 | 0.2236 | -87.1% | -87.1% | one seed |
| 256 | M3 (C): percentile-band mask | 42 | 0.2927 | 0.2236 | -23.6% | -23.6% | one seed |
| 256 | M1: top-k + KL distillation of the weights | 42, 0, 1 | 0.2443 | 0.2252 | -8.3%, -6.7%, -8.6% | -7.8% | no claim |
<!-- generated by scripts/published_tables.py against: end -->

<!-- generated by scripts/published_tables.py benchmarks: start -->
### Benchmarks, the method against each baseline on the seeds both were scored on

The method's accuracy less the arm's, in points, mean over the seeds in common (a bracket: the seeds). "Every seed": the method is ahead on that benchmark in each of them. The reported runs of the method and of top-k + trained correction kept no checkpoint at some settings, so the seeds in common are fewer than three there.

| Neurons a layer | Arm | Seeds in common | ARC-Easy, points | HellaSwag, points | MMLU, points | Ahead in every seed on |
|---|---|---|---|---|---|---|
| 32 | Top-k + trained correction | 0, 1 | +1.3 | +2.3 | +1.9 | ARC-Easy, HellaSwag |
| 32 | M2: top-k + trained correction with the rank-1 term | 0, 1 | +1.2 | +1.7 | +0.6 | ARC-Easy, HellaSwag |
| 32 | M1: top-k + KL distillation of the weights | 0, 1 | +1.9 | +1.4 | +1.0 | ARC-Easy, HellaSwag |
| 64 | Top-k alone | 42 | +18.6 | +10.8 | +10.5 | ARC-Easy, HellaSwag, MMLU |
| 64 | Top-k + trained correction | 42, 0, 1 | +1.9 | +0.8 | +0.2 | ARC-Easy |
| 64 | M2: top-k + trained correction with the rank-1 term | 42, 0, 1 | +2.8 | +1.6 | +0.0 | ARC-Easy, HellaSwag |
| 64 | M3 (P): percentile-band mask | 42 | +19.7 | +8.2 | +10.6 | ARC-Easy, HellaSwag, MMLU |
| 64 | M3 (C): percentile-band mask | 42 | +0.5 | +1.2 | +6.0 | ARC-Easy, HellaSwag, MMLU |
| 64 | M1: top-k + KL distillation of the weights | 42, 0, 1 | +1.6 | +0.1 | +1.0 | ARC-Easy |
| 128 | Top-k alone | 42 | +15.8 | +8.8 | +10.0 | ARC-Easy, HellaSwag, MMLU |
| 128 | Top-k + trained correction | 42, 0, 1 | +2.7 | +0.9 | +4.6 | ARC-Easy, HellaSwag |
| 128 | M2: top-k + trained correction with the rank-1 term | 42, 0, 1 | +2.7 | +1.5 | +3.7 | ARC-Easy, HellaSwag, MMLU |
| 128 | M3 (P): percentile-band mask | 42 | +19.0 | +10.0 | +10.6 | ARC-Easy, HellaSwag, MMLU |
| 128 | M3 (C): percentile-band mask | 42 | +3.7 | +1.4 | +4.2 | ARC-Easy, HellaSwag, MMLU |
| 128 | M1: top-k + KL distillation of the weights | 42, 0, 1 | +2.1 | +0.2 | +0.2 | ARC-Easy |
| 256 | Top-k + trained correction | 0, 1 | -1.4 | +0.2 | -0.3 | none |
| 256 | M2: top-k + trained correction with the rank-1 term | 0, 1 | -0.1 | +1.3 | -0.1 | HellaSwag |
| 256 | M1: top-k + KL distillation of the weights | 0, 1 | -1.8 | +0.5 | -2.2 | none |
<!-- generated by scripts/published_tables.py benchmarks: end -->

<!-- generated by scripts/published_tables.py bands: start -->
### M3: the count before any rescaling, and the two ways of scoring at exactly K

"As fitted": the bands as calibrated on the unmodified model, every layer masked at once (and, for (C), as the correction was trained). "Each layer at K": one factor a layer on the band widths (the brief's rule for this arm; the benchmarks are scored there). "Total at K": one common factor, the routine every other threshold arm is scored by.

| Neurons a layer | Arm | Seed | Count as fitted, a layer (smallest to largest layer) | KL as fitted | KL, each layer at K | KL, total at K | Common factor |
|---|---|---|---|---|---|---|---|
| 32 | M3 (P) | 42 | 27.8 (2.0 to 58.3) | 5.6940 | 5.4296 | 5.5981 | 0.958 |
| 32 | M3 (C) | 42 | 38.4 (15.0 to 61.0) | 0.6045 | 0.6121 | 0.6276 | 1.064 |
| 64 | M3 (P) | 42 | 52.3 (3.1 to 102.9) | 5.1729 | 4.7456 | 4.9675 | 0.937 |
| 64 | M3 (C) | 42 | 78.3 (48.4 to 109.3) | 0.4638 | 0.4779 | 0.4891 | 1.079 |
| 128 | M3 (P) | 42 | 104.0 (9.9 to 182.6) | 4.0169 | 3.4381 | 3.5655 | 0.932 |
| 128 | M3 (C) | 42 | 167.1 (127.8 to 205.3) | 0.3579 | 0.3859 | 0.3909 | 1.121 |
| 256 | M3 (P) | 42 | 217.2 (62.8 to 316.1) | 2.0439 | 1.7312 | 1.6642 | 0.938 |
| 256 | M3 (C) | 42 | 327.6 (255.6 to 375.8) | 0.2648 | 0.2927 | 0.2953 | 1.133 |

On the unmodified model's calibration tokens (the check of the fit):

| Neurons a layer | Calibration tokens | Values beyond each edge | A neuron's kept share over the share asked for, lowest and highest | A layer's count, lowest and highest |
|---|---|---|---|---|
| 32 | 127,500 | 664 | 0.5067, 0.9999 | 31.99, 32.00 |
| 64 | 127,500 | 1,328 | 0.5033, 0.9999 | 63.98, 63.99 |
| 128 | 127,500 | 2,656 | 0.5016, 0.9999 | 127.97, 127.99 |
| 256 | 127,500 | 5,312 | 0.5008, 0.9999 | 255.93, 255.98 |
<!-- generated by scripts/published_tables.py bands: end -->

<!-- generated by scripts/published_tables.py home: start -->
### A check of the band mask where its source reports it

M3 (P) at the Goodfire report's own three bands, nothing trained, as fitted (no rescaling). The report's numbers are for a 35B mixture-of-experts model on its own text and are set beside ours only to show the regime.

| Band | Share of activations ablated | Count as fitted, a layer | Test KL as fitted | Loss increase | Top-1 agreement | The report: share ablated, KL, loss increase |
|---|---|---|---|---|---|---|
| P25 to P75 | 50% | 1493 of 3,072 | 0.1188 | 0.0292 | 0.814 | 49.7%, 0.033, 0.010 |
| P10 to P90 | 80% | 560 of 3,072 | 0.6184 | 0.4685 | 0.616 | 78.6%, 0.088, 0.040 |
| P5 to P95 | 90% | 265 of 3,072 | 1.5996 | 1.4147 | 0.434 | 88.8%, 0.162, 0.091 |

How evenly the fitted bands keep their neurons, on the unmodified model's calibration tokens:

| Neurons a layer | A neuron's kept share over the share asked for: lowest, 1st percentile, median, 99th, highest | Neurons more than 5% away, of 86,016 | A layer's count, lowest and highest |
|---|---|---|---|
| 32 | 0.507, 1.000, 1.000, 1.000, 1.000 | 1 | 31.99, 32.00 |
| 64 | 0.503, 1.000, 1.000, 1.000, 1.000 | 1 | 63.98, 63.99 |
| 128 | 0.502, 1.000, 1.000, 1.000, 1.000 | 1 | 127.97, 127.99 |
| 256 | 0.501, 1.000, 1.000, 1.000, 1.000 | 1 | 255.93, 255.98 |
<!-- generated by scripts/published_tables.py home: end -->

<!-- generated by scripts/published_tables.py references: start -->
### Reference rows: released transcoders, every MLP replaced, no error term

Not matched to K and, for the cross-layer transcoders, on another checkpoint: no difference to the method is computed.

| Reference | Checkpoint | Leading BOS | Features a layer | Active a layer | Active in total | Test KL | Loss increase | Top-1 agreement | ARC-Easy | HellaSwag | MMLU | IOI | MCQA |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Per-layer transcoders (as already reported) | Qwen/Qwen3-0.6B | no | 163,840 | 44.6 | 1248 | 8.5959 | 8.2568 | 0.022 | 0.282 | 0.282 | 0.245 | -0.146 | -0.871 |
| Per-layer transcoders (as already reported) | Qwen/Qwen3-0.6B | yes | 163,840 | 87.4 | 2447 | 8.8572 | 8.4755 | 0.009 | 0.265 | 0.263 | 0.244 | -0.146 | -0.871 |
| R1: cross-layer transcoders (reference: different checkpoint, count not matched) | Qwen/Qwen3-0.6B-Base | no | 20,480 | 5.7 | 160 | 3.4389 | 3.4165 | 0.207 | 0.351 | 0.299 | 0.220 | -0.052 | 1.165 |
| R1: cross-layer transcoders (reference: different checkpoint, count not matched) | Qwen/Qwen3-0.6B-Base | yes | 20,480 | 14.0 | 391 | 5.2003 | 5.1772 | 0.084 | 0.317 | 0.278 | 0.242 | -0.052 | 1.155 |

- R1 without a leading BOS: with the error term on, KL 3.96e-04 and top-1 agreement 0.9919 on 64 contexts (transcoders in bfloat16, as scored). On the checkpoint's own inputs, unexplained variance 0.195 (0.129 to 0.373 by layer) and 4.2 active features a layer (116 in total); the model card states about 23% and about 115.
  With the transcoders in single precision the same check gives KL 1.45e-08 and top-1 agreement 1.0000 on 16 contexts.
- R1 with a leading BOS: with the error term on, KL 3.98e-04 and top-1 agreement 0.9909 on 64 contexts (transcoders in bfloat16, as scored). On the checkpoint's own inputs, unexplained variance 0.182 (0.112 to 0.370 by layer) and 4.2 active features a layer (116 in total); the model card states about 23% and about 115.
  With the transcoders in single precision the same check gives KL 5.95e-07 and top-1 agreement 0.9998 on 16 contexts.
- The cross-layer transcoders' checkpoint itself (Qwen/Qwen3-0.6B-Base), without a leading BOS: ARC-Easy 0.653, HellaSwag 0.560, MMLU 0.492.
- The cross-layer transcoders' checkpoint itself (Qwen/Qwen3-0.6B-Base), with a leading BOS: ARC-Easy 0.689, HellaSwag 0.559, MMLU 0.500.
<!-- generated by scripts/published_tables.py references: end -->

<!-- generated by scripts/published_tables.py close: start -->
### Close or not (seed 42, within 25% of the method at 64 or at 128 a layer)

| Arm | 64 a layer | 128 a layer | Close |
|---|---|---|---|
| M2 | 0.4396 against 0.3573 (+23.0%) | 0.3262 against 0.2823 (+15.5%) | yes |
| M1 | 0.4454 against 0.3573 (+24.6%) | 0.3324 against 0.2823 (+17.8%) | yes |
| M3 (C) | 0.4779 / 0.4891 against 0.3573 (+33.7%) | 0.3859 / 0.3909 against 0.2823 (+36.7%) | no |
<!-- generated by scripts/published_tables.py close: end -->

### Is each one worth carrying to Qwen3-1.7B and the larger models

| Baseline | How close it came to the method | Cost on Qwen3-0.6B | Trouble | Worth carrying |
|---|---|---|---|---|
| M1 | 8% to 29% above on three-seed means (the method is 8% to 22% below it); the nearest baseline at 256 | 12 runs, about an hour each on a 48 GB card: about $10 | Needs 31 GB on a 0.6B model (a second copy of the model, its gradients and optimiser state), and each checkpoint is the whole model. On Qwen3-8B and 14B it would not fit one 80 GB card as built | Yes, as the one baseline that trains something other than the correction; plan its memory first, and Qwen3-1.7B is the natural next step |
| M2 | 13% to 19% above; within 0.6% of top-k + trained correction | 12 runs of 35 minutes on a 24 GB card: about $4 | None. The source gives no formula, so the row has to stay labelled as our reading | Little to gain: it would repeat the top-k + trained correction row on every model. One sentence and this table may be enough |
| M3 (P) | 8 to 13 times the method's KL | 4 scorings, no training: under $1 | None. One neuron in 86,016 falls short of its share because of tied values | As a no-training row it is cheap on any model, but it says only that the rule was not built for 1% to 8% of a layer |
| M3 (C) | 31% to 37% above (seed 42) | 4 runs: about $1.70 | Its count drifts 20% to 30% over K while the correction trains, so it is scored away from where it trained | Not needed: it is behind top-k + trained correction at every budget, and the pairing is ours, not the source's |
| R1 | Not comparable (3.4 nats on another checkpoint, count not matched) | One scoring of 20 minutes on a 48 GB card; 18 GB of weights | The checkpoint is not in the model library's list and was loaded through the instruct model's architecture | The collection also has Qwen3-1.7B-Base; nothing for 8B or 14B |

### Settings as used, and why each can be defended

| Arm | Setting | Value used | Why |
|---|---|---|---|
| M1 | Optimiser | Adam with the fused step (AdamW at weight decay 0), betas 0.9 and 0.999, epsilon 1e-8 | The source gives none for this stage; the standard choice for fine-tuning every weight |
| M1 | Rate and schedule | 1e-5 after 200 linear warm-up updates, then constant | The low end of the usual range for fine-tuning all weights of a pretrained language model; the schedule is Shabalin and Piotrowski's published one |
| M1 | Gradient clipping | norm 1.0 (every update of every run was clipped; the largest norm seen was 2,438) | Standard for full fine-tuning |
| M1 | Budget | 40,000 contexts of 256 tokens, 8 an update, 5,000 updates, one pass | Equal training budget across arms |
| M1 | What is trained | 751,984,000 numbers: every weight of the library's copy of the model (its input and output embeddings are separate parameters there) | "All weights are trained" |
| M1 | Mask | the K largest of \|a\| per token and layer, the rest zeroed, applied at every update | As the source states it |
| M2 | Everything but the term | the tuned top-k + trained correction arm: Adam, 1e-4 after 100 warm-up updates, cosine decay to a tenth, no clipping; dropped neurons at their mean over the first 128 contexts | The arm it extends; its rate was chosen on validation for that arm |
| M2 | Rank-1 parameters | 229,376 numbers (per layer and sign, 3,072 + 1,024); the same group and rate (1e-4); q from zero, p uniform within 1/sqrt(3072) | The same rate as the rest of the correction; the arm starts exactly as the arm it extends |
| M3 | Calibration | the first 500 contexts of the run's training order (127,500 scored tokens) on the unmodified model: 664, 1,328, 2,656 and 5,312 values beyond each edge of a neuron's band at 32, 64, 128 and 256 a layer | The narrowest tail rests on several hundred values a neuron |
| M3 | Value inside the band | the neuron's mean over the same 500 contexts | The source says "mean-ablating" and names no constant |
| M3 (C) | Trained correction | exactly the tuned arm's settings (1e-4) | The same component at the same settings in every arm |

No rate was searched and no run was repeated to improve a baseline. M1's fallback (a rerun at 3e-6 if the training KL stayed above its starting value for 200 updates in a row after warm-up) was not triggered by any run.

<!-- generated by scripts/published_tables.py health: start -->
### Health numbers of every trained run (reported, not acted on)

Probe KL: the 8 held-out contexts every run measures before its first update and at its last (at the count it trains at). Change over the last tenth: the training KL's mean over the last twentieth of the updates against the twentieth before it. A run is marked failed only if its final probe KL is above its starting one.

| Neurons a layer | Arm | Seed | Probe KL at the start | at the end | Validation KL at the end (400 contexts) | Training KL, change over the last tenth | Failed |
|---|---|---|---|---|---|---|---|
| 32 | Top-k + trained correction | 42 | 3.9536 | 0.5293 | 0.5477 | -0.9% | no |
| 32 | Top-k + trained correction | 0 | 3.9464 | 0.5394 | 0.5464 | -2.7% | no |
| 32 | Top-k + trained correction | 1 | 3.9863 | 0.5495 | 0.5489 | -2.6% | no |
| 32 | M2: top-k + trained correction with the rank-1 term | 42 | 3.9536 | 0.5232 | 0.5445 | -0.7% | no |
| 32 | M2: top-k + trained correction with the rank-1 term | 0 | 3.9464 | 0.5401 | 0.5460 | -2.8% | no |
| 32 | M2: top-k + trained correction with the rank-1 term | 1 | 3.9863 | 0.5422 | 0.5433 | -2.4% | no |
| 32 | M3 (C): percentile-band mask | 42 | 6.3865 | 0.6102 | 0.6067 | -0.2% | no |
| 32 | M1: top-k + KL distillation of the weights | 42 | 8.2543 | 0.5668 | 0.5769 | -0.9% | no |
| 32 | M1: top-k + KL distillation of the weights | 0 | 8.2543 | 0.5820 | 0.6048 | +3.3% | no |
| 32 | M1: top-k + KL distillation of the weights | 1 | 8.2543 | 0.5733 | 0.5766 | -2.6% | no |
| 32 | The method | 42 | 4.4158 | 0.4466 | 0.4559 | -1.0% | no |
| 32 | The method | 0 | 4.4521 | 0.4446 | 0.4612 | -2.4% | no |
| 32 | The method | 1 | 4.4489 | 0.4353 | 0.4529 | -2.4% | no |
| 64 | Top-k + trained correction | 42 | 2.9132 | 0.4225 | 0.4292 | -0.9% | no |
| 64 | Top-k + trained correction | 0 | 2.9360 | 0.4236 | 0.4320 | -3.0% | no |
| 64 | Top-k + trained correction | 1 | 2.8786 | 0.4284 | 0.4359 | -2.5% | no |
| 64 | M2: top-k + trained correction with the rank-1 term | 42 | 2.9132 | 0.4324 | 0.4415 | -1.2% | no |
| 64 | M2: top-k + trained correction with the rank-1 term | 0 | 2.9360 | 0.4293 | 0.4292 | -3.0% | no |
| 64 | M2: top-k + trained correction with the rank-1 term | 1 | 2.8786 | 0.4323 | 0.4312 | -2.7% | no |
| 64 | M3 (C): percentile-band mask | 42 | 5.6642 | 0.4600 | 0.4646 | -0.7% | no |
| 64 | M1: top-k + KL distillation of the weights | 42 | 5.6291 | 0.4444 | 0.4459 | -1.0% | no |
| 64 | M1: top-k + KL distillation of the weights | 0 | 5.6291 | 0.4377 | 0.4454 | -3.0% | no |
| 64 | M1: top-k + KL distillation of the weights | 1 | 5.6291 | 0.4488 | 0.4471 | -2.5% | no |
| 64 | The method | 42 | 3.0808 | 0.3517 | 0.3576 | -1.7% | no |
| 64 | The method | 0 | 3.0823 | 0.3706 | 0.3745 | -3.6% | no |
| 64 | The method | 1 | 3.1104 | 0.3596 | 0.3593 | -2.0% | no |
| 128 | Top-k + trained correction | 42 | 1.8276 | 0.3183 | 0.3319 | -1.4% | no |
| 128 | Top-k + trained correction | 0 | 1.7957 | 0.3263 | 0.3340 | -2.6% | no |
| 128 | Top-k + trained correction | 1 | 1.7039 | 0.3204 | 0.3287 | -3.0% | no |
| 128 | M2: top-k + trained correction with the rank-1 term | 42 | 1.8276 | 0.3169 | 0.3283 | -1.2% | no |
| 128 | M2: top-k + trained correction with the rank-1 term | 0 | 1.7957 | 0.3232 | 0.3354 | -3.6% | no |
| 128 | M2: top-k + trained correction with the rank-1 term | 1 | 1.7039 | 0.3228 | 0.3303 | -2.4% | no |
| 128 | M3 (C): percentile-band mask | 42 | 4.6471 | 0.3635 | 0.3611 | -0.8% | no |
| 128 | M1: top-k + KL distillation of the weights | 42 | 2.9725 | 0.3303 | 0.3337 | -0.9% | no |
| 128 | M1: top-k + KL distillation of the weights | 0 | 2.9725 | 0.3289 | 0.3330 | -2.9% | no |
| 128 | M1: top-k + KL distillation of the weights | 1 | 2.9725 | 0.3375 | 0.3338 | -2.6% | no |
| 128 | The method | 42 | 1.9032 | 0.2727 | 0.2827 | -1.3% | no |
| 128 | The method | 0 | 1.9390 | 0.2773 | 0.2881 | -3.9% | no |
| 128 | The method | 1 | 1.9315 | 0.2756 | 0.2860 | -2.6% | no |
| 256 | Top-k + trained correction | 42 | 0.7567 | 0.2466 | 0.2574 | -1.7% | no |
| 256 | Top-k + trained correction | 0 | 0.8029 | 0.2456 | 0.2512 | -4.2% | no |
| 256 | Top-k + trained correction | 1 | 0.7692 | 0.2440 | 0.2545 | -3.0% | no |
| 256 | M2: top-k + trained correction with the rank-1 term | 42 | 0.7567 | 0.2383 | 0.2518 | -1.6% | no |
| 256 | M2: top-k + trained correction with the rank-1 term | 0 | 0.8029 | 0.2552 | 0.2607 | -4.1% | no |
| 256 | M2: top-k + trained correction with the rank-1 term | 1 | 0.7692 | 0.2456 | 0.2505 | -2.8% | no |
| 256 | M3 (C): percentile-band mask | 42 | 2.0966 | 0.2559 | 0.2632 | -0.9% | no |
| 256 | M1: top-k + KL distillation of the weights | 42 | 1.6262 | 0.2457 | 0.2451 | -0.9% | no |
| 256 | M1: top-k + KL distillation of the weights | 0 | 1.6262 | 0.2386 | 0.2433 | -3.0% | no |
| 256 | M1: top-k + KL distillation of the weights | 1 | 1.6262 | 0.2451 | 0.2436 | -2.1% | no |
| 256 | The method | 42 | 0.7490 | 0.2147 | 0.2246 | -2.0% | no |
| 256 | The method | 0 | 0.7552 | 0.2223 | 0.2290 | -3.6% | no |
| 256 | The method | 1 | 0.7362 | 0.2176 | 0.2249 | -2.6% | no |
<!-- generated by scripts/published_tables.py health: end -->

### Departures from each source

| Baseline | Item | The source | What we ran |
|---|---|---|---|
| M1 | Model | Qwen3.6-35B-A3B, a mixture of experts; a neuron's score includes its expert's routing weight | Qwen3-0.6B, dense; the score is the neuron value's size |
| M1 | Mask | the 320 strongest of each layer's 4,096 routed neurons per token (7.8% kept), the rest zeroed | the K strongest by \|a\| of each layer's 3,072 neurons per token, K = 32 to 256 (1.0% to 8.3% kept), the rest zeroed |
| M1 | Stages | distillation, then reinforcement learning with verifiable rewards | the distillation stage only |
| M1 | Text and tokens | the unmasked model's own reasoning traces plus 20% general web and reasoning text; 91M tokens over 1,000 steps | our OpenWebText contexts; 10.2M tokens over 5,000 updates of 8 contexts, one pass |
| M1 | Loss | KL against the unmasked model as teacher | the same |
| M1 | Optimiser and rate | not stated for this stage (1e-6 for the later reinforcement-learning stage) | Adam (AdamW at weight decay 0), 1e-5 after 200 warm-up updates and constant after, gradient norm clipped at 1.0 |
| M1 | What is trained | all weights | all weights of the library's copy of the model, in which the input and output embeddings are separate parameters |
| M2 | The term itself | "a per-neuron rank-1 contribution gated on the (sign-split) activation, with positive and negative-activation regimes receiving independent rank-1 vectors"; no formula | our reading: per layer and sign, a vector p over neurons and a vector q over the residual stream; the layer's output gains (sum of p over the kept neurons of that sign) times q |
| M2 | Initialisation | not stated | q at zero, p uniform within 1/sqrt(3072) (with both at zero neither would get a gradient); the arm starts identical to top-k + trained correction |
| M2 | Loss | per-layer reconstruction error plus a KL scaled to match it | KL only |
| M2 | Optimiser | Muon for the matrices, Adam for the 1D parameters; 1e-4, 200 warm-up steps, no decay | Adam for everything; 1e-4, 100 warm-up updates, cosine decay to a tenth (the tuned arm's settings) |
| M2 | Dropped neurons and ranking | zero; top-k by \|a\| | the neuron's mean; top-k by distance from the mean |
| M2 | Text and tokens | FineWeb, 10,000 steps of 32 sequences of 128 tokens with accumulation 4 (about 164M tokens) | our OpenWebText contexts, 10.2M tokens |
| M3 | Bands | P25–P75, P10–P90, P5–P95: 49.7%, 78.6% and 88.8% of activations ablated | bands that ablate 99.0%, 97.9%, 95.8% and 91.7% (K = 32, 64, 128, 256) |
| M3 | Percentiles | each neuron's own, over "all its activations across a corpus"; corpus and size not stated for the bands | each neuron's own, over 127,500 tokens (500 training contexts) of the unmodified model |
| M3 | Value inside the band | "mean-ablating"; the constant is not stated | the neuron's mean over the same 500 contexts |
| M3 | Model | the mixture of experts above, without routing weights for these rows | Qwen3-0.6B, dense |
| M3 | Count | whatever the fixed bands give | reported as fitted, and rescaled to exactly K two ways |
| M3 (C) | Trained correction | none | ours, at the tuned arm's settings (our pairing) |
| R1 | Checkpoint | Qwen3-0.6B-Base | the same (not the checkpoint our arms use) |
| R1 | Text | not our text | our test contexts and benchmarks, without and with a leading BOS |
| R1 | Count | about 115 active features (the model card) | as released; not matched to K |

### Where the work departs from the task as written

- **Scoring at exactly K.** The task says the existing matched scoring brings each layer's mean count to K. It does not: it applies one common factor to every threshold of the mask, so that the total over the 28 layers is 28 K; a layer's own count is free. The method and both cut-off arms were scored that way. For M3 the task asks for one factor a layer, so both are reported: "each layer at K" (the headline, and what its benchmarks are scored at) and "total at K". The two differ by 1% to 5%, and no conclusion depends on which is read.
- **M2's start.** The task says the rank-1 parameters start at zero. With both factors at zero neither ever receives a gradient (each one's gradient is proportional to the other), so the term would stay zero and the arm would be top-k + trained correction run twice; a unit test shows this. The output factor starts at zero and the per-neuron factor at a small random value, so the arm still starts identical to the arm it extends.
- **M2's reading.** Appendix A.1 gives no formula. It calls the rank-1 vectors "1D parameters" trained with Adam, apart from the 2D matrices, which rules out one learned output vector per neuron (the task's reading 2) and leaves reading 1. A third reading fits the wording too (one trained gain per neuron and sign on the neuron's own output direction); it is not one of the task's two and was not run.
- **M3's check at full size.** The task asks that every neuron be kept on a share of calibration tokens within 5% of the share asked for. At each budget one neuron of 86,016 is not: it is kept on half its share, because many of its calibration values are equal at one edge of its band and a value on an edge counts as inside. Every layer's count is within 0.03% of K.
- **R1's check with the error term.** With the error term on, the replaced model is 4.0e-4 nats from the checkpoint (top-1 agreement 0.991 to 0.992), not zero, when the transcoders are held in bfloat16 as circuit-tracer's own example loads them and as they were scored. With them in single precision the same check gives 1.4e-8 nats and top-1 agreement 1.0000 without a leading BOS, and 5.9e-7 and 0.9998 with one (16 contexts each). The hooks, shapes and layer order are therefore right, and the 4.0e-4 is half-precision arithmetic.
- **Three additions, none of them a trained run.** (1) The paper's top-k alone row at the four budgets with its checkpoint kept, so that the main table has its benchmark scores; at 64 and 128 it reproduces the reported 2.6327 and 1.4917 exactly. (2) M3 (P) at the Goodfire report's own three bands, because its numbers at our budgets were far worse than either prediction and the implementation had to be ruled out. (3) The single-precision check of R1 above.
- **Order.** Stages B, C and D ran side by side on separate machines after stage A's checks had passed, not one after the other. The order in the task guards a stop for money, and the whole plan was far inside its cap.
- **The noise lines.** The task quotes 1.4% for one run. That figure is the spread measured between two data orders; the improvement loop's own line for one run against one run was three times it, 4.3%. A rerun of the tuned arm with the same seed and order reproduces its test KL to four decimals, so M2's run-by-run differences from it (-2.0% to +4.1%) come from the term and its random start, and they average out over three seeds.
- **Differences by seed.** The task asks for the mean of the per-seed differences; the earlier tables of this report give the difference of the means. The two agree to 0.1 point here.

### Predictions, written before the runs, against what came out

| | The lead author's | Mine | Outcome |
|---|---|---|---|
| M2 | Within 3% of top-k + trained correction at every budget | Within 2% on the three-seed mean | Both confirmed on the means (within 0.6%). Single runs differ from the same seed's tuned run by -2.0% to +4.1% |
| M3 (P) | Near the earlier mask alone (0.99 at 64), far below top-k alone | 1.2 to 2.2 nats at 64, below top-k alone; its count above K before rescaling | Both refuted: 4.75 nats at 64, above top-k alone at every budget; the count as fitted is below K on the mean, with late layers keeping 2 to 10 at 32 a layer |
| M3 (C) | Between 0.3776 and 0.4037 at 64; close | 0.42 to 0.47 at 64, about where top-k + trained correction is; close, more likely than not | Both refuted: 0.4779 at 64 (0.4891 with the total at K), 11.6% above top-k + trained correction of the same seed, and not close |
| R1 | Several nats | 3 to 9 nats, top-1 agreement under 30%, benchmarks near chance, unexplained variance near the card's 23% | Confirmed: 3.44 nats, 20.7%, ARC-Easy 0.351 against the checkpoint's own 0.653; 19.5% unexplained |
| M1 | Not predicted; it may fall below every frozen arm | Ends at about 0.75 at 64 (0.5 to 1.1), above top-k + trained correction; not below the method | It ended at 0.4459, below my range and 3.5% above top-k + trained correction; at 256 it is below top-k + trained correction; never below the method |

### Cost

The account held $199.80 before the first machine and $181.39 after the last was destroyed: **$18.41 of the $40 cap**, against the task's estimate of $21.50 to $30. Fifteen machines were rented between 01:58 and 05:05 UTC on 14 December (RTX 4090s for M2 and M3, L40S and one RTX 6000 Ada for M1 and R1); each was destroyed only after its expected files were on the laptop from the commit it was sent, and none is listed now. One launch cost about five idle minutes on four machines (a staged file made the shipping script refuse), and the first R1 scoring stopped on a check of the checkpoint's architecture that was too strict.

## Published baselines on Qwen3-1.7B and Qwen3-8B

15 December 2026. The same baselines as on Qwen3-0.6B, carried to the two larger models on the Alliance cluster Fir (H100 cards, no cost). Every arm is built from that model's own tuned top-k + trained correction run: its rate, batch, contexts and seed order. Qwen3-8B uses the stable recipe of its reference runs (frozen model in half precision, gradient norm clipped at 10, 3e-5). The tables are written by `scripts/published_tables.py --test il17` and `--test il8`.

- **On Qwen3-8B one baseline is below the method.** M1 (top-k with every weight of the model trained) has a lower test KL than the method at 128 and at 256 neurons a layer, in all three seeds: 0.5282 against 0.5404 (the method 2.3% higher) and 0.4158 against 0.4539 (9.2% higher). At 32 and 64 the method is lower in all three seeds (8.1% and 4.4%). On benchmarks M1 is ahead of the method on MMLU at every budget there (2.0 to 4.3 points) and on HellaSwag at 128 and 256 (2.4 and 2.0 points). It is also below top-k + trained correction at every budget on that model (4% to 16%). It trains 8.2 billion numbers against the method's 1.2 billion, changes the model's own weights, and needs four 80 GB cards.
- **On Qwen3-1.7B no baseline is below the method** at any budget or seed, and M1 is behind top-k + trained correction there: 6% to 11% above it where it trained cleanly, and four of its twelve runs collapsed at the brief's rate (all three seeds at 128 a layer). Rerun once at 3e-6, as the brief allows for a failed run, they did not collapse and ended 5% to 8% above top-k + trained correction (16% for the one rerun made outside the rule).
- **M2 (the rank-1 term) is top-k + trained correction again on both models**: within 1.2% of it on every three-seed mean (Qwen3-1.7B 0.7107, 0.5609, 0.4096, 0.2973; Qwen3-8B 0.8757, 0.7264, 0.5912, 0.4906). The method is 11% to 16% below it on Qwen3-1.7B and 7.5% to 11.8% on Qwen3-8B, in every seed.
- **M3 behaves as on Qwen3-0.6B, only worse.** As published it is at 4.1 to 6.9 nats on Qwen3-1.7B and 6.1 to 6.8 on Qwen3-8B; it is worse than top-k alone everywhere except Qwen3-1.7B at 32 a layer (6.91 against 7.56). With our trained correction it is 22% to 24% above top-k + trained correction on Qwen3-1.7B and 30% to 33% on Qwen3-8B (seed 42), and its count drifts far from K on Qwen3-8B (up to 848 a layer for a budget of 256).
- **R1 exists for Qwen3-1.7B-Base only** (no cross-layer transcoders are released for Qwen3-8B): 4.11 nats with every MLP replaced (3.95 with a leading BOS), benchmarks near chance.
- The method's three-seed means and both reference arms are the ones already reported for these models; nothing about them was rerun.

### What differs from the Qwen3-0.6B runs

- **Runs.** 36 a model: M2 and M1 on three seeds at the four budgets, M3 (P) and M3 (C) on seed 42, top-k alone on seed 42. M1 has all three seeds from the start (on Qwen3-0.6B the last four were added in stage E). Five reruns of M1 on Qwen3-1.7B at 3e-6. All 77 ran to their full 5,000 updates on H100 cards on Fir; a node whose GPU would not start killed nine runs in their first minute, and they were run again elsewhere.
- **Budget.** Each model's own: 20,000 contexts, 2 contexts a batch and two batches an update, 5,000 updates (Qwen3-0.6B: 40,000 contexts, 8 an update). Top-k + trained correction's rate is the one chosen for that model (Qwen3-1.7B: 1e-4 at 32 and 64, 3e-5 at 128 and 256; Qwen3-8B: 3e-5 with the gradient norm clipped at 10). M1's settings are the brief's on both (1e-5 after 200 warm-up updates, constant, clipped at 1).
- **M1 on Qwen3-8B is spread over four cards.** Its trained copy, gradients and Adam's two moments come to about 160 GB, so the copy's 36 layers sit on four cards, nine each. This changes only where a layer sits. Checked on Qwen3-1.7B, which fits one card (`scripts/check_spread.py`): the loss and all 423 parameters' gradients are bitwise equal on one card and on four; a single card is bitwise repeatable; but with PyTorch's own gradient clipping the two departed at the fourth update, because it sums the norm card by card and Adam turns a difference in the last bits into different updates. With the norm summed in the parameters' order on one device (`optim.clip: placement_free`) a 60-update run through the real training loop is identical on one card and on four in every update, in the test KL and in every benchmark score. M1 on both larger models uses that clipping; Qwen3-0.6B's runs predate it.
- **M1's trained copy is in single precision** on Qwen3-8B, where the frozen model (the teacher, and the reference of every score) is held in half precision as in that model's other arms: a rate of 1e-5 is below half precision's steps.
- **Collapses.** The brief's test for a failed M1 run (training KL above its starting value for 200 updates in a row) catches none of the Qwen3-1.7B runs that went from about 0.5 nats to about 3 partway through, because they still end below where they started. A second rule was fixed after the first such runs and before the others finished: collapsed if the last 250 updates are more than 1.2 times the best 250. Four runs met it and were rerun once at 3e-6. A fifth (32 a layer, seed 1) began the same collapse in its last 20 updates, too late for the rule; it is reported as it ran, and its rerun is labelled as outside the rule. No Qwen3-8B run collapsed or diverged.
- **R1.** Scored in half precision as on Qwen3-0.6B (error term on: 1.5e-4 nats). The single-precision check was not repeated: these transcoders would take 68 GB. The model card's own figures were not read for this checkpoint.
- **Qwen3-1.7B's seed-0 row of top-k + trained correction at 64 and 128** is the reported data-order-0 run, as in the earlier tables; nothing in that arm draws a random number.
- **Benchmarks.** The seeds in common with the method are fewer than three where a reported run kept no checkpoint; the table says which.

### Qwen3-1.7B

<!-- generated by scripts/published_tables.py main il17: start -->
### Test KL and benchmark scores, by budget

Mean over the seeds run; a bracket names the seeds when they are not all three (42, 0, 1). KL, loss increase and top-1 agreement: 2,000 test contexts at exactly K. ARC-Easy, HellaSwag, MMLU: accuracy. IOI, MCQA: the logit difference kept, as a share of the unmodified model's.

**32 neurons a layer**

| Arm | What it is | Trained numbers | Test KL | Loss increase | Top-1 agreement | ARC-Easy | HellaSwag | MMLU | IOI | MCQA |
|---|---|---|---|---|---|---|---|---|---|---|
| Top-k alone | nothing trained | 0 | 7.5563 [42] | 7.2106 [42] | 0.107 [42] | 0.304 [42] | 0.279 [42] | 0.227 [42] | -0.036 [42] | -0.609 [42] |
| Top-k + trained correction | re-mixing + bypass; tuned | 234,938,368 | 0.7188 | 0.4415 | 0.618 | 0.551 [0, 1] | 0.423 [0, 1] | 0.308 [0, 1] | 0.667 [0, 1] | 0.865 [0, 1] |
| M2: top-k + trained correction with the rank-1 term | our reading of the rank-1 form | 235,397,120 | 0.7107 | 0.4368 | 0.619 | 0.568 | 0.426 | 0.288 | 0.677 | 1.000 |
| M3 (P): percentile-band mask | as published | 0 | 6.9102 [42] | 6.4512 [42] | 0.074 [42] | 0.299 [42] | 0.271 [42] | 0.218 [42] | -0.018 [42] | -0.912 [42] |
| M3 (C): percentile-band mask | + trained correction (our pairing) | 234,938,368 | 0.8647 [42] | 0.6054 [42] | 0.584 [42] | 0.566 [42] | 0.424 [42] | 0.278 [42] | 0.620 [42] | 1.535 [42] |
| M1: top-k + KL distillation of the weights | weights trained | 2,032,176,512 | 0.8549 | 0.5603 | 0.588 | 0.555 | 0.409 | 0.310 | 0.671 | 0.817 |
| M1 again at 3e-6, for the seeds whose run collapsed | weights trained; the brief's fallback rate | 2,032,176,512 | 0.8464 [1] | 0.5604 [1] | 0.586 [1] | 0.562 [1] | 0.415 [1] | 0.301 [1] | 0.605 [1] | 0.577 [1] |
| The method |  | 235,110,400 | 0.6326 | 0.3652 | 0.633 | 0.593 [0, 1] | 0.446 [0, 1] | 0.318 [0, 1] | 0.689 [0, 1] | 0.702 [0, 1] |
| Unmodified model |  | 0 | 0 | 0 | 1 | 0.723 | 0.613 | 0.547 | 1 | 1 |

**64 neurons a layer**

| Arm | What it is | Trained numbers | Test KL | Loss increase | Top-1 agreement | ARC-Easy | HellaSwag | MMLU | IOI | MCQA |
|---|---|---|---|---|---|---|---|---|---|---|
| Top-k alone | nothing trained | 0 | 5.1420 [42] | 4.7352 [42] | 0.174 [42] | 0.322 [42] | 0.285 [42] | 0.216 [42] | -0.070 [42] | -0.208 [42] |
| Top-k + trained correction | re-mixing + bypass; tuned | 234,938,368 | 0.5632 | 0.2970 | 0.657 | 0.626 [42, 1] | 0.464 [42, 1] | 0.360 [42, 1] | 0.765 [42, 1] | 1.023 [42, 1] |
| M2: top-k + trained correction with the rank-1 term | our reading of the rank-1 form | 235,397,120 | 0.5609 | 0.2933 | 0.658 | 0.613 | 0.464 | 0.340 | 0.744 | 0.694 |
| M3 (P): percentile-band mask | as published | 0 | 6.1399 [42] | 5.6327 [42] | 0.086 [42] | 0.311 [42] | 0.290 [42] | 0.217 [42] | -0.016 [42] | -0.598 [42] |
| M3 (C): percentile-band mask | + trained correction (our pairing) | 234,938,368 | 0.6778 [42] | 0.4241 [42] | 0.628 [42] | 0.611 [42] | 0.460 [42] | 0.291 [42] | 0.654 [42] | 1.848 [42] |
| M1: top-k + KL distillation of the weights | weights trained | 2,032,176,512 | 0.8695 | 0.5750 | 0.594 | 0.590 | 0.433 | 0.308 | 0.674 | 0.570 |
| M1 again at 3e-6, for the seeds whose run collapsed | weights trained; the brief's fallback rate | 2,032,176,512 | 0.6180 [0] | 0.3506 [0] | 0.638 [0] | 0.617 [0] | 0.466 [0] | 0.336 [0] | 0.708 [0] | 0.618 [0] |
| The method |  | 235,110,400 | 0.4707 | 0.2161 | 0.679 | 0.642 | 0.488 | 0.354 | 0.748 | 0.538 |
| Unmodified model |  | 0 | 0 | 0 | 1 | 0.723 | 0.613 | 0.547 | 1 | 1 |

**128 neurons a layer**

| Arm | What it is | Trained numbers | Test KL | Loss increase | Top-1 agreement | ARC-Easy | HellaSwag | MMLU | IOI | MCQA |
|---|---|---|---|---|---|---|---|---|---|---|
| Top-k alone | nothing trained | 0 | 2.8206 [42] | 2.4733 [42] | 0.327 [42] | 0.391 [42] | 0.355 [42] | 0.235 [42] | -0.090 [42] | 0.003 [42] |
| Top-k + trained correction | re-mixing + bypass; tuned | 234,938,368 | 0.4093 | 0.1691 | 0.702 | 0.672 [42, 1] | 0.510 [42, 1] | 0.412 [42, 1] | 0.828 [42, 1] | 1.141 [42, 1] |
| M2: top-k + trained correction with the rank-1 term | our reading of the rank-1 form | 235,397,120 | 0.4096 | 0.1683 | 0.701 | 0.670 | 0.511 | 0.398 | 0.808 | 0.972 |
| M3 (P): percentile-band mask | as published | 0 | 5.3837 [42] | 4.8751 [42] | 0.122 [42] | 0.343 [42] | 0.304 [42] | 0.221 [42] | -0.015 [42] | -0.728 [42] |
| M3 (C): percentile-band mask | + trained correction (our pairing) | 234,938,368 | 0.5049 [42] | 0.2770 [42] | 0.669 [42] | 0.636 [42] | 0.518 [42] | 0.392 [42] | 0.783 [42] | 1.494 [42] |
| M1: top-k + KL distillation of the weights | weights trained | 2,032,176,512 | 2.9124 | 2.4753 | 0.292 | 0.311 | 0.258 | 0.220 | -0.134 | -1.032 |
| M1 again at 3e-6, for the seeds whose run collapsed | weights trained; the brief's fallback rate | 2,032,176,512 | 0.4362 | 0.1887 | 0.692 | 0.657 | 0.512 | 0.409 | 0.824 | 0.382 |
| The method |  | 235,110,400 | 0.3537 | 0.1158 | 0.718 | 0.682 | 0.524 | 0.400 | 0.813 | 0.510 |
| Unmodified model |  | 0 | 0 | 0 | 1 | 0.723 | 0.613 | 0.547 | 1 | 1 |

**256 neurons a layer**

| Arm | What it is | Trained numbers | Test KL | Loss increase | Top-1 agreement | ARC-Easy | HellaSwag | MMLU | IOI | MCQA |
|---|---|---|---|---|---|---|---|---|---|---|
| Top-k alone | nothing trained | 0 | 1.2883 [42] | 1.0193 [42] | 0.510 [42] | 0.513 [42] | 0.432 [42] | 0.327 [42] | 0.038 [42] | 0.264 [42] |
| Top-k + trained correction | re-mixing + bypass; tuned | 234,938,368 | 0.2956 | 0.0731 | 0.744 | 0.701 [0, 1] | 0.558 [0, 1] | 0.441 [0, 1] | 0.885 [0, 1] | 0.492 [0, 1] |
| M2: top-k + trained correction with the rank-1 term | our reading of the rank-1 form | 235,397,120 | 0.2973 | 0.0739 | 0.744 | 0.694 | 0.548 | 0.452 | 0.868 | 0.564 |
| M3 (P): percentile-band mask | as published | 0 | 4.0576 [42] | 3.6142 [42] | 0.221 [42] | 0.408 [42] | 0.378 [42] | 0.226 [42] | -0.028 [42] | -0.866 [42] |
| M3 (C): percentile-band mask | + trained correction (our pairing) | 234,938,368 | 0.3645 [42] | 0.1439 [42] | 0.715 [42] | 0.681 [42] | 0.548 [42] | 0.447 [42] | 0.840 [42] | 1.089 [42] |
| M1: top-k + KL distillation of the weights | weights trained | 2,032,176,512 | 0.3256 | 0.0908 | 0.732 | 0.679 | 0.540 | 0.448 | 0.826 | 0.489 |
| The method |  | 235,110,400 | 0.2600 | 0.0437 | 0.756 | 0.709 [0, 1] | 0.561 [0, 1] | 0.454 [0, 1] | 0.899 [0, 1] | 0.311 [0, 1] |
| Unmodified model |  | 0 | 0 | 0 | 1 | 0.723 | 0.613 | 0.547 | 1 | 1 |
<!-- generated by scripts/published_tables.py main il17: end -->

<!-- generated by scripts/published_tables.py against il17: start -->
### The method against each baseline

For an arm with three seeds: the method's difference in each seed (method less arm, over the arm), their mean, and the reading by the existing rule (lower in every seed and at least 15% lower on the mean = "beats"; otherwise the signed difference and no claim). For an arm with one seed: seed 42 against seed 42, no reading. Noise: 1.4% for one run, 2.9% for a three-seed mean.

| Neurons a layer | Arm | Seeds | Arm, test KL | The method | Difference by seed | Mean of the differences | Reading |
|---|---|---|---|---|---|---|---|
| 32 | Top-k alone | 42 | 7.5563 | 0.6288 | -91.7% | -91.7% | one seed |
| 32 | Top-k + trained correction | 42, 0, 1 | 0.7188 | 0.6326 | -11.2%, -11.7%, -13.0% | -12.0% | no claim |
| 32 | M2: top-k + trained correction with the rank-1 term | 42, 0, 1 | 0.7107 | 0.6326 | -10.2%, -11.2%, -11.6% | -11.0% | no claim |
| 32 | M3 (P): percentile-band mask | 42 | 6.9102 | 0.6288 | -90.9% | -90.9% | one seed |
| 32 | M3 (C): percentile-band mask | 42 | 0.8647 | 0.6288 | -27.3% | -27.3% | one seed |
| 32 | M1: top-k + KL distillation of the weights | 42, 0, 1 | 0.8549 | 0.6326 | -19.4%, -17.8%, -37.3% | -24.8% | beats |
| 32 | M1 again at 3e-6, for the seeds whose run collapsed | 1 | 0.8464 | 0.6372 | -24.7% | -24.7% | reruns only |
| 64 | Top-k alone | 42 | 5.1420 | 0.4726 | -90.8% | -90.8% | one seed |
| 64 | Top-k + trained correction | 42, 0, 1 | 0.5632 | 0.4707 | -13.7%, -17.2%, -18.3% | -16.4% | beats |
| 64 | M2: top-k + trained correction with the rank-1 term | 42, 0, 1 | 0.5609 | 0.4707 | -13.7%, -16.5%, -18.0% | -16.0% | beats |
| 64 | M3 (P): percentile-band mask | 42 | 6.1399 | 0.4726 | -92.3% | -92.3% | one seed |
| 64 | M3 (C): percentile-band mask | 42 | 0.6778 | 0.4726 | -30.3% | -30.3% | one seed |
| 64 | M1: top-k + KL distillation of the weights | 42, 0, 1 | 0.8695 | 0.4707 | -19.6%, -66.5%, -22.7% | -36.3% | beats |
| 64 | M1 again at 3e-6, for the seeds whose run collapsed | 0 | 0.6180 | 0.4761 | -23.0% | -23.0% | reruns only |
| 128 | Top-k alone | 42 | 2.8206 | 0.3498 | -87.6% | -87.6% | one seed |
| 128 | Top-k + trained correction | 42, 0, 1 | 0.4093 | 0.3537 | -13.9%, -14.0%, -12.9% | -13.6% | no claim |
| 128 | M2: top-k + trained correction with the rank-1 term | 42, 0, 1 | 0.4096 | 0.3537 | -14.4%, -13.8%, -12.8% | -13.7% | no claim |
| 128 | M3 (P): percentile-band mask | 42 | 5.3837 | 0.3498 | -93.5% | -93.5% | one seed |
| 128 | M3 (C): percentile-band mask | 42 | 0.5049 | 0.3498 | -30.7% | -30.7% | one seed |
| 128 | M1: top-k + KL distillation of the weights | 42, 0, 1 | 2.9124 | 0.3537 | -87.4%, -87.8%, -88.3% | -87.8% | beats |
| 128 | M1 again at 3e-6, for the seeds whose run collapsed | 42, 0, 1 | 0.4362 | 0.3537 | -19.9%, -17.9%, -19.0% | -18.9% | reruns only |
| 256 | Top-k alone | 42 | 1.2883 | 0.2593 | -79.9% | -79.9% | one seed |
| 256 | Top-k + trained correction | 42, 0, 1 | 0.2956 | 0.2600 | -12.3%, -10.9%, -12.9% | -12.0% | no claim |
| 256 | M2: top-k + trained correction with the rank-1 term | 42, 0, 1 | 0.2973 | 0.2600 | -14.3%, -10.9%, -12.4% | -12.5% | no claim |
| 256 | M3 (P): percentile-band mask | 42 | 4.0576 | 0.2593 | -93.6% | -93.6% | one seed |
| 256 | M3 (C): percentile-band mask | 42 | 0.3645 | 0.2593 | -28.9% | -28.9% | one seed |
| 256 | M1: top-k + KL distillation of the weights | 42, 0, 1 | 0.3256 | 0.2600 | -20.3%, -19.9%, -20.2% | -20.1% | beats |
<!-- generated by scripts/published_tables.py against il17: end -->

<!-- generated by scripts/published_tables.py benchmarks il17: start -->
### Benchmarks, the method against each baseline on the seeds both were scored on

The method's accuracy less the arm's, in points, mean over the seeds in common (a bracket: the seeds). "Every seed": the method is ahead on that benchmark in each of them. The reported runs of the method and of top-k + trained correction kept no checkpoint at some settings, so the seeds in common are fewer than three there.

| Neurons a layer | Arm | Seeds in common | ARC-Easy, points | HellaSwag, points | MMLU, points | Ahead in every seed on |
|---|---|---|---|---|---|---|
| 32 | Top-k + trained correction | 0, 1 | +4.2 | +2.3 | +1.0 | ARC-Easy, HellaSwag, MMLU |
| 32 | M2: top-k + trained correction with the rank-1 term | 0, 1 | +2.8 | +1.7 | +3.2 | ARC-Easy, HellaSwag, MMLU |
| 32 | M1: top-k + KL distillation of the weights | 0, 1 | +3.7 | +3.8 | +0.7 | ARC-Easy, HellaSwag, MMLU |
| 32 | M1 again at 3e-6, for the seeds whose run collapsed | 1 | +3.3 | +2.9 | +0.8 | ARC-Easy, HellaSwag, MMLU |
| 64 | Top-k alone | 42 | +32.0 | +20.6 | +13.3 | ARC-Easy, HellaSwag, MMLU |
| 64 | Top-k + trained correction | 42, 1 | +2.0 | +2.4 | -0.5 | ARC-Easy, HellaSwag |
| 64 | M2: top-k + trained correction with the rank-1 term | 42, 0, 1 | +2.9 | +2.4 | +1.4 | ARC-Easy, HellaSwag |
| 64 | M3 (P): percentile-band mask | 42 | +33.2 | +20.1 | +13.2 | ARC-Easy, HellaSwag, MMLU |
| 64 | M3 (C): percentile-band mask | 42 | +3.1 | +3.1 | +5.8 | ARC-Easy, HellaSwag, MMLU |
| 64 | M1: top-k + KL distillation of the weights | 42, 0, 1 | +5.2 | +5.5 | +4.6 | ARC-Easy, HellaSwag, MMLU |
| 64 | M1 again at 3e-6, for the seeds whose run collapsed | 0 | +1.9 | +2.2 | +1.6 | ARC-Easy, HellaSwag, MMLU |
| 128 | Top-k alone | 42 | +29.5 | +17.1 | +17.6 | ARC-Easy, HellaSwag, MMLU |
| 128 | Top-k + trained correction | 42, 1 | +0.9 | +1.8 | -0.3 | HellaSwag |
| 128 | M2: top-k + trained correction with the rank-1 term | 42, 0, 1 | +1.2 | +1.4 | +0.2 | ARC-Easy, HellaSwag |
| 128 | M3 (P): percentile-band mask | 42 | +34.3 | +22.2 | +19.0 | ARC-Easy, HellaSwag, MMLU |
| 128 | M3 (C): percentile-band mask | 42 | +4.9 | +0.8 | +1.9 | ARC-Easy, HellaSwag, MMLU |
| 128 | M1: top-k + KL distillation of the weights | 42, 0, 1 | +37.2 | +26.7 | +18.1 | ARC-Easy, HellaSwag, MMLU |
| 128 | M1 again at 3e-6, for the seeds whose run collapsed | 42, 0, 1 | +2.6 | +1.2 | -0.9 | ARC-Easy, HellaSwag |
| 256 | Top-k + trained correction | 0, 1 | +0.8 | +0.4 | +1.4 | ARC-Easy, HellaSwag, MMLU |
| 256 | M2: top-k + trained correction with the rank-1 term | 0, 1 | +1.5 | +0.9 | -0.1 | ARC-Easy, HellaSwag |
| 256 | M1: top-k + KL distillation of the weights | 0, 1 | +2.7 | +2.4 | +0.1 | ARC-Easy, HellaSwag |
<!-- generated by scripts/published_tables.py benchmarks il17: end -->

<!-- generated by scripts/published_tables.py collapses il17: start -->
### M1: which runs collapsed

A run has collapsed if its training KL over the last 250 updates is more than 1.2 times its lowest mean over any 250 updates in a row (fixed after Qwen3-1.7B's first runs, before the others finished). The brief's own test (above the starting KL for 200 updates in a row) is given beside it. A collapsed run was run once more at 3e-6, the brief's fallback rate.

| Neurons a layer | Seed | Test KL at 1e-5 | Best 250 updates | Last 250 updates | Collapsed | Diverged by the brief's test | Test KL of the rerun at 3e-6 |
|---|---|---|---|---|---|---|---|
| 32 | 42 | 0.7799 | 0.7802 | 0.7805 | no | no | - |
| 32 | 0 | 0.7689 | 0.7667 | 0.7745 | no | no | - |
| 32 | 1 | 1.0159 | 0.7754 | 0.7919 | no | no | 0.8464 |
| 64 | 42 | 0.5876 | 0.5866 | 0.5866 | no | no | - |
| 64 | 0 | 1.4210 | 0.5946 | 1.1766 | yes | no | 0.6180 |
| 64 | 1 | 0.6000 | 0.5950 | 0.5976 | no | no | - |
| 128 | 42 | 2.7801 | 0.4780 | 2.7317 | yes | no | 0.4369 |
| 128 | 0 | 2.9502 | 0.4701 | 2.9772 | yes | no | 0.4366 |
| 128 | 1 | 3.0067 | 0.4503 | 3.0478 | yes | no | 0.4352 |
| 256 | 42 | 0.3255 | 0.3240 | 0.3242 | no | no | - |
| 256 | 0 | 0.3263 | 0.3192 | 0.3287 | no | no | - |
| 256 | 1 | 0.3249 | 0.3221 | 0.3225 | no | no | - |
<!-- generated by scripts/published_tables.py collapses il17: end -->

<!-- generated by scripts/published_tables.py bands il17: start -->
### M3: the count before any rescaling, and the two ways of scoring at exactly K

"As fitted": the bands as calibrated on the unmodified model, every layer masked at once (and, for (C), as the correction was trained). "Each layer at K": one factor a layer on the band widths (the brief's rule for this arm; the benchmarks are scored there). "Total at K": one common factor, the routine every other threshold arm is scored by.

| Neurons a layer | Arm | Seed | Count as fitted, a layer (smallest to largest layer) | KL as fitted | KL, each layer at K | KL, total at K | Common factor |
|---|---|---|---|---|---|---|---|
| 32 | M3 (P) | 42 | 34.2 (1.3 to 265.4) | 7.1967 | 6.9102 | 7.2317 | 1.026 |
| 32 | M3 (C) | 42 | 64.4 (17.3 to 113.6) | 0.6940 | 0.8647 | 0.9076 | 1.295 |
| 64 | M3 (P) | 42 | 54.3 (1.2 to 257.1) | 6.6402 | 6.1399 | 6.5411 | 0.946 |
| 64 | M3 (C) | 42 | 119.7 (51.0 to 198.2) | 0.5403 | 0.6778 | 0.7021 | 1.281 |
| 128 | M3 (P) | 42 | 93.9 (2.2 to 276.0) | 6.1932 | 5.3837 | 5.7945 | 0.897 |
| 128 | M3 (C) | 42 | 155.3 (87.4 to 234.5) | 0.4789 | 0.5049 | 0.5222 | 1.076 |
| 256 | M3 (P) | 42 | 175.6 (8.6 to 346.0) | 5.1190 | 4.0576 | 4.2235 | 0.872 |
| 256 | M3 (C) | 42 | 304.5 (221.3 to 399.2) | 0.3392 | 0.3645 | 0.3697 | 1.077 |

On the unmodified model's calibration tokens (the check of the fit):

| Neurons a layer | Calibration tokens | Values beyond each edge | A neuron's kept share over the share asked for, lowest and highest | A layer's count, lowest and highest |
|---|---|---|---|---|
| 32 | 127,500 | 332 | 0.9969, 0.9999 | 32.00, 32.00 |
| 64 | 127,500 | 664 | 0.9984, 0.9999 | 63.99, 63.99 |
| 128 | 127,500 | 1,328 | 0.9992, 0.9999 | 127.99, 127.99 |
| 256 | 127,500 | 2,656 | 0.9997, 0.9999 | 255.98, 255.98 |
<!-- generated by scripts/published_tables.py bands il17: end -->

<!-- generated by scripts/published_tables.py references il17: start -->
### Reference rows: released transcoders, every MLP replaced, no error term

Not matched to K and, for the cross-layer transcoders, on another checkpoint: no difference to the method is computed.

| Reference | Checkpoint | Leading BOS | Features a layer | Active a layer | Active in total | Test KL | Loss increase | Top-1 agreement | ARC-Easy | HellaSwag | MMLU | IOI | MCQA |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Per-layer transcoders (as already reported) | Qwen/Qwen3-1.7B | no | 163,840 | 20.4 | 570 | 11.7012 | 11.6546 | 0.031 | 0.273 | 0.269 | 0.220 | -0.108 | -1.196 |
| Per-layer transcoders (as already reported) | Qwen/Qwen3-1.7B | yes | 163,840 | 30.3 | 849 | 12.2346 | 12.2445 | 0.026 | 0.272 | 0.284 | 0.221 | -0.108 | -1.196 |
| R1: cross-layer transcoders (reference: different checkpoint, count not matched) | Qwen/Qwen3-1.7B-Base | no | 20,480 | 4.2 | 117 | 4.1133 | 4.0848 | 0.183 | 0.316 | 0.281 | 0.251 | -0.568 | 0.436 |
| R1: cross-layer transcoders (reference: different checkpoint, count not matched) | Qwen/Qwen3-1.7B-Base | yes | 20,480 | 4.1 | 116 | 3.9519 | 3.9341 | 0.191 | 0.313 | 0.286 | 0.222 | -0.568 | 0.436 |

- R1 without a leading BOS: with the error term on, KL 1.46e-04 and top-1 agreement 0.9951 on 64 contexts (transcoders in bfloat16, as scored). On the checkpoint's own inputs, unexplained variance 0.185 (0.085 to 0.967 by layer) and 4.8 active features a layer (133 in total).
- R1 with a leading BOS: with the error term on, KL 1.33e-04 and top-1 agreement 0.9942 on 64 contexts (transcoders in bfloat16, as scored). On the checkpoint's own inputs, unexplained variance 0.182 (0.084 to 0.462 by layer) and 4.8 active features a layer (133 in total).
- The cross-layer transcoders' checkpoint itself (Qwen/Qwen3-1.7B-Base), without a leading BOS: ARC-Easy 0.737, HellaSwag 0.678, MMLU 0.601.
- The cross-layer transcoders' checkpoint itself (Qwen/Qwen3-1.7B-Base), with a leading BOS: ARC-Easy 0.769, HellaSwag 0.685, MMLU 0.595.
<!-- generated by scripts/published_tables.py references il17: end -->

### Qwen3-8B

<!-- generated by scripts/published_tables.py main il8: start -->
### Test KL and benchmark scores, by budget

Mean over the seeds run; a bracket names the seeds when they are not all three (42, 0, 1). KL, loss increase and top-1 agreement: 2,000 test contexts at exactly K. ARC-Easy, HellaSwag, MMLU: accuracy. IOI, MCQA: the logit difference kept, as a share of the unmodified model's.

**32 neurons a layer**

| Arm | What it is | Trained numbers | Test KL | Loss increase | Top-1 agreement | ARC-Easy | HellaSwag | MMLU | IOI | MCQA |
|---|---|---|---|---|---|---|---|---|---|---|
| Top-k alone | nothing trained | 0 | 6.1872 [42] | 5.6577 [42] | 0.064 [42] | 0.298 [42] | 0.259 [42] | 0.219 [42] | -0.007 [42] | -0.441 [42] |
| Top-k + trained correction | re-mixing + bypass; tuned | 1,208,107,008 | 0.8803 | 0.6114 | 0.594 | 0.644 | 0.478 | 0.303 | 0.640 | -0.008 |
| M2: top-k + trained correction with the rank-1 term | our reading of the rank-1 form | 1,209,286,656 | 0.8757 | 0.6066 | 0.595 | 0.632 | 0.475 | 0.309 | 0.686 | -0.000 |
| M3 (P): percentile-band mask | as published | 0 | 6.7826 [42] | 6.2851 [42] | 0.059 [42] | 0.263 [42] | 0.262 [42] | 0.219 [42] | -0.004 [42] | -0.560 [42] |
| M3 (C): percentile-band mask | + trained correction (our pairing) | 1,208,107,008 | 1.1561 [42] | 0.8770 [42] | 0.540 [42] | 0.622 [42] | 0.476 [42] | 0.274 [42] | 0.513 [42] | 0.086 [42] |
| M1: top-k + KL distillation of the weights | weights trained | 8,191,845,760 | 0.8403 | 0.5819 | 0.603 | 0.646 | 0.495 | 0.364 | 0.598 | -0.302 |
| The method |  | 1,208,549,376 | 0.7725 | 0.5146 | 0.616 | 0.669 | 0.518 | 0.343 | 0.681 | 0.034 |
| Unmodified model |  | 0 | 0 | 0 | 1 | 0.833 | 0.761 | 0.706 | 1 | 1 |

**64 neurons a layer**

| Arm | What it is | Trained numbers | Test KL | Loss increase | Top-1 agreement | ARC-Easy | HellaSwag | MMLU | IOI | MCQA |
|---|---|---|---|---|---|---|---|---|---|---|
| Top-k alone | nothing trained | 0 | 5.7645 [42] | 5.1976 [42] | 0.084 [42] | 0.327 [42] | 0.276 [42] | 0.220 [42] | -0.024 [42] | -0.412 [42] |
| Top-k + trained correction | re-mixing + bypass; tuned | 1,208,107,008 | 0.7228 | 0.4699 | 0.628 | 0.682 | 0.535 | 0.376 | 0.717 | -0.056 |
| M2: top-k + trained correction with the rank-1 term | our reading of the rank-1 form | 1,209,286,656 | 0.7264 | 0.4720 | 0.627 | 0.680 | 0.541 | 0.382 | 0.674 | -0.075 |
| M3 (P): percentile-band mask | as published | 0 | 6.5625 [42] | 6.0503 [42] | 0.062 [42] | 0.291 [42] | 0.262 [42] | 0.219 [42] | -0.006 [42] | -0.465 [42] |
| M3 (C): percentile-band mask | + trained correction (our pairing) | 1,208,107,008 | 0.9573 [42] | 0.7019 [42] | 0.578 [42] | 0.676 [42] | 0.524 [42] | 0.348 [42] | 0.632 [42] | 0.262 [42] |
| M1: top-k + KL distillation of the weights | weights trained | 8,191,845,760 | 0.6733 | 0.4354 | 0.640 | 0.691 | 0.556 | 0.429 | 0.691 | -0.268 |
| The method |  | 1,208,549,376 | 0.6435 | 0.3991 | 0.647 | 0.706 | 0.560 | 0.386 | 0.672 | -0.001 |
| Unmodified model |  | 0 | 0 | 0 | 1 | 0.833 | 0.761 | 0.706 | 1 | 1 |

**128 neurons a layer**

| Arm | What it is | Trained numbers | Test KL | Loss increase | Top-1 agreement | ARC-Easy | HellaSwag | MMLU | IOI | MCQA |
|---|---|---|---|---|---|---|---|---|---|---|
| Top-k alone | nothing trained | 0 | 5.2410 [42] | 4.6830 [42] | 0.127 [42] | 0.351 [42] | 0.310 [42] | 0.223 [42] | -0.038 [42] | -0.429 [42] |
| Top-k + trained correction | re-mixing + bypass; tuned | 1,208,107,008 | 0.5939 | 0.3546 | 0.661 | 0.720 | 0.584 | 0.421 | 0.718 | -0.180 |
| M2: top-k + trained correction with the rank-1 term | our reading of the rank-1 form | 1,209,286,656 | 0.5912 | 0.3527 | 0.661 | 0.720 | 0.586 | 0.427 | 0.668 | -0.038 |
| M3 (P): percentile-band mask | as published | 0 | 6.4001 [42] | 5.8895 [42] | 0.075 [42] | 0.301 [42] | 0.273 [42] | 0.219 [42] | -0.009 [42] | -0.371 [42] |
| M3 (C): percentile-band mask | + trained correction (our pairing) | 1,208,107,008 | 0.7761 [42] | 0.5491 [42] | 0.616 [42] | 0.722 [42] | 0.561 [42] | 0.419 [42] | 0.630 [42] | 0.093 [42] |
| M1: top-k + KL distillation of the weights | weights trained | 8,191,845,760 | 0.5282 | 0.3071 | 0.676 | 0.733 | 0.619 | 0.483 | 0.736 | -0.444 |
| The method |  | 1,208,549,376 | 0.5404 | 0.3092 | 0.674 | 0.736 [0, 1] | 0.598 [0, 1] | 0.461 [0, 1] | 0.726 [0, 1] | 0.095 [0, 1] |
| Unmodified model |  | 0 | 0 | 0 | 1 | 0.833 | 0.761 | 0.706 | 1 | 1 |

**256 neurons a layer**

| Arm | What it is | Trained numbers | Test KL | Loss increase | Top-1 agreement | ARC-Easy | HellaSwag | MMLU | IOI | MCQA |
|---|---|---|---|---|---|---|---|---|---|---|
| Top-k alone | nothing trained | 0 | 3.9455 [42] | 3.4605 [42] | 0.224 [42] | 0.396 [42] | 0.364 [42] | 0.231 [42] | -0.040 [42] | -0.402 [42] |
| Top-k + trained correction | re-mixing + bypass; tuned | 1,208,107,008 | 0.4911 | 0.2675 | 0.689 | 0.752 | 0.631 | 0.477 | 0.765 | -0.037 |
| M2: top-k + trained correction with the rank-1 term | our reading of the rank-1 form | 1,209,286,656 | 0.4906 | 0.2665 | 0.690 | 0.750 | 0.626 | 0.465 | 0.733 | -0.065 |
| M3 (P): percentile-band mask | as published | 0 | 6.0611 [42] | 5.5392 [42] | 0.084 [42] | 0.346 [42] | 0.266 [42] | 0.219 [42] | -0.024 [42] | -0.345 [42] |
| M3 (C): percentile-band mask | + trained correction (our pairing) | 1,208,107,008 | 0.6566 [42] | 0.4494 [42] | 0.642 [42] | 0.744 [42] | 0.605 [42] | 0.459 [42] | 0.535 [42] | 0.242 [42] |
| M1: top-k + KL distillation of the weights | weights trained | 8,191,845,760 | 0.4158 | 0.2108 | 0.710 | 0.763 | 0.661 | 0.539 | 0.767 | -0.178 |
| The method |  | 1,208,549,376 | 0.4539 | 0.2332 | 0.699 | 0.761 | 0.641 | 0.500 | 0.731 | 0.072 |
| Unmodified model |  | 0 | 0 | 0 | 1 | 0.833 | 0.761 | 0.706 | 1 | 1 |
<!-- generated by scripts/published_tables.py main il8: end -->

<!-- generated by scripts/published_tables.py against il8: start -->
### The method against each baseline

For an arm with three seeds: the method's difference in each seed (method less arm, over the arm), their mean, and the reading by the existing rule (lower in every seed and at least 15% lower on the mean = "beats"; otherwise the signed difference and no claim). For an arm with one seed: seed 42 against seed 42, no reading. Noise: 1.4% for one run, 2.9% for a three-seed mean.

| Neurons a layer | Arm | Seeds | Arm, test KL | The method | Difference by seed | Mean of the differences | Reading |
|---|---|---|---|---|---|---|---|
| 32 | Top-k alone | 42 | 6.1872 | 0.7698 | -87.6% | -87.6% | one seed |
| 32 | Top-k + trained correction | 42, 0, 1 | 0.8803 | 0.7725 | -12.4%, -11.6%, -12.8% | -12.2% | no claim |
| 32 | M2: top-k + trained correction with the rank-1 term | 42, 0, 1 | 0.8757 | 0.7725 | -11.7%, -11.7%, -11.9% | -11.8% | no claim |
| 32 | M3 (P): percentile-band mask | 42 | 6.7826 | 0.7698 | -88.7% | -88.7% | one seed |
| 32 | M3 (C): percentile-band mask | 42 | 1.1561 | 0.7698 | -33.4% | -33.4% | one seed |
| 32 | M1: top-k + KL distillation of the weights | 42, 0, 1 | 0.8403 | 0.7725 | -8.2%, -7.8%, -8.3% | -8.1% | no claim |
| 64 | Top-k alone | 42 | 5.7645 | 0.6456 | -88.8% | -88.8% | one seed |
| 64 | Top-k + trained correction | 42, 0, 1 | 0.7228 | 0.6435 | -10.9%, -10.8%, -11.2% | -11.0% | no claim |
| 64 | M2: top-k + trained correction with the rank-1 term | 42, 0, 1 | 0.7264 | 0.6435 | -11.5%, -12.1%, -10.6% | -11.4% | no claim |
| 64 | M3 (P): percentile-band mask | 42 | 6.5625 | 0.6456 | -90.2% | -90.2% | one seed |
| 64 | M3 (C): percentile-band mask | 42 | 0.9573 | 0.6456 | -32.6% | -32.6% | one seed |
| 64 | M1: top-k + KL distillation of the weights | 42, 0, 1 | 0.6733 | 0.6435 | -4.3%, -3.8%, -5.1% | -4.4% | no claim |
| 128 | Top-k alone | 42 | 5.2410 | 0.5390 | -89.7% | -89.7% | one seed |
| 128 | Top-k + trained correction | 42, 0, 1 | 0.5939 | 0.5404 | -9.5%, -8.3%, -9.2% | -9.0% | no claim |
| 128 | M2: top-k + trained correction with the rank-1 term | 42, 0, 1 | 0.5912 | 0.5404 | -8.8%, -8.6%, -8.4% | -8.6% | no claim |
| 128 | M3 (P): percentile-band mask | 42 | 6.4001 | 0.5390 | -91.6% | -91.6% | one seed |
| 128 | M3 (C): percentile-band mask | 42 | 0.7761 | 0.5390 | -30.5% | -30.5% | one seed |
| 128 | M1: top-k + KL distillation of the weights | 42, 0, 1 | 0.5282 | 0.5404 | +2.0%, +2.8%, +2.2% | +2.3% | no claim; **the baseline is lower** |
| 256 | Top-k alone | 42 | 3.9455 | 0.4552 | -88.5% | -88.5% | one seed |
| 256 | Top-k + trained correction | 42, 0, 1 | 0.4911 | 0.4539 | -7.7%, -7.0%, -8.0% | -7.6% | no claim |
| 256 | M2: top-k + trained correction with the rank-1 term | 42, 0, 1 | 0.4906 | 0.4539 | -7.3%, -7.7%, -7.5% | -7.5% | no claim |
| 256 | M3 (P): percentile-band mask | 42 | 6.0611 | 0.4552 | -92.5% | -92.5% | one seed |
| 256 | M3 (C): percentile-band mask | 42 | 0.6566 | 0.4552 | -30.7% | -30.7% | one seed |
| 256 | M1: top-k + KL distillation of the weights | 42, 0, 1 | 0.4158 | 0.4539 | +9.4%, +9.5%, +8.7% | +9.2% | no claim; **the baseline is lower** |
<!-- generated by scripts/published_tables.py against il8: end -->

<!-- generated by scripts/published_tables.py benchmarks il8: start -->
### Benchmarks, the method against each baseline on the seeds both were scored on

The method's accuracy less the arm's, in points, mean over the seeds in common (a bracket: the seeds). "Every seed": the method is ahead on that benchmark in each of them. The reported runs of the method and of top-k + trained correction kept no checkpoint at some settings, so the seeds in common are fewer than three there.

| Neurons a layer | Arm | Seeds in common | ARC-Easy, points | HellaSwag, points | MMLU, points | Ahead in every seed on |
|---|---|---|---|---|---|---|
| 32 | Top-k alone | 42 | +37.2 | +27.1 | +11.3 | ARC-Easy, HellaSwag, MMLU |
| 32 | Top-k + trained correction | 42, 0, 1 | +2.5 | +4.0 | +4.0 | ARC-Easy, HellaSwag, MMLU |
| 32 | M2: top-k + trained correction with the rank-1 term | 42, 0, 1 | +3.6 | +4.3 | +3.4 | ARC-Easy, HellaSwag, MMLU |
| 32 | M3 (P): percentile-band mask | 42 | +40.7 | +26.8 | +11.3 | ARC-Easy, HellaSwag, MMLU |
| 32 | M3 (C): percentile-band mask | 42 | +4.8 | +5.4 | +5.8 | ARC-Easy, HellaSwag, MMLU |
| 32 | M1: top-k + KL distillation of the weights | 42, 0, 1 | +2.2 | +2.3 | -2.0 | ARC-Easy, HellaSwag |
| 64 | Top-k alone | 42 | +39.1 | +29.0 | +15.6 | ARC-Easy, HellaSwag, MMLU |
| 64 | Top-k + trained correction | 42, 0, 1 | +2.3 | +2.6 | +1.0 | ARC-Easy, HellaSwag, MMLU |
| 64 | M2: top-k + trained correction with the rank-1 term | 42, 0, 1 | +2.6 | +2.0 | +0.4 | ARC-Easy, HellaSwag, MMLU |
| 64 | M3 (P): percentile-band mask | 42 | +42.7 | +30.4 | +15.7 | ARC-Easy, HellaSwag, MMLU |
| 64 | M3 (C): percentile-band mask | 42 | +4.2 | +4.2 | +2.8 | ARC-Easy, HellaSwag, MMLU |
| 64 | M1: top-k + KL distillation of the weights | 42, 0, 1 | +1.4 | +0.5 | -4.3 | ARC-Easy |
| 128 | Top-k + trained correction | 0, 1 | +1.7 | +1.1 | +3.4 | ARC-Easy, HellaSwag, MMLU |
| 128 | M2: top-k + trained correction with the rank-1 term | 0, 1 | +2.1 | +1.5 | +1.9 | ARC-Easy, HellaSwag, MMLU |
| 128 | M1: top-k + KL distillation of the weights | 0, 1 | +0.5 | -2.4 | -2.7 | none |
| 256 | Top-k alone | 42 | +36.2 | +27.1 | +29.1 | ARC-Easy, HellaSwag, MMLU |
| 256 | Top-k + trained correction | 42, 0, 1 | +0.9 | +1.0 | +2.3 | HellaSwag, MMLU |
| 256 | M2: top-k + trained correction with the rank-1 term | 42, 0, 1 | +1.1 | +1.5 | +3.5 | ARC-Easy, HellaSwag, MMLU |
| 256 | M3 (P): percentile-band mask | 42 | +41.3 | +36.9 | +30.3 | ARC-Easy, HellaSwag, MMLU |
| 256 | M3 (C): percentile-band mask | 42 | +1.5 | +3.0 | +6.3 | ARC-Easy, HellaSwag, MMLU |
| 256 | M1: top-k + KL distillation of the weights | 42, 0, 1 | -0.2 | -2.0 | -3.9 | none |
<!-- generated by scripts/published_tables.py benchmarks il8: end -->

<!-- generated by scripts/published_tables.py collapses il8: start -->
### M1: which runs collapsed

A run has collapsed if its training KL over the last 250 updates is more than 1.2 times its lowest mean over any 250 updates in a row (fixed after Qwen3-1.7B's first runs, before the others finished). The brief's own test (above the starting KL for 200 updates in a row) is given beside it. A collapsed run was run once more at 3e-6, the brief's fallback rate.

| Neurons a layer | Seed | Test KL at 1e-5 | Best 250 updates | Last 250 updates | Collapsed | Diverged by the brief's test | Test KL of the rerun at 3e-6 |
|---|---|---|---|---|---|---|---|
| 32 | 42 | 0.8383 | 0.8411 | 0.8428 | no | no | - |
| 32 | 0 | 0.8397 | 0.8327 | 0.8471 | no | no | - |
| 32 | 1 | 0.8429 | 0.8306 | 0.8327 | no | no | - |
| 64 | 42 | 0.6749 | 0.6780 | 0.6791 | no | no | - |
| 64 | 0 | 0.6692 | 0.6619 | 0.6728 | no | no | - |
| 64 | 1 | 0.6758 | 0.6672 | 0.6694 | no | no | - |
| 128 | 42 | 0.5286 | 0.5308 | 0.5327 | no | no | - |
| 128 | 0 | 0.5277 | 0.5210 | 0.5298 | no | no | - |
| 128 | 1 | 0.5283 | 0.5233 | 0.5243 | no | no | - |
| 256 | 42 | 0.4162 | 0.4156 | 0.4186 | no | no | - |
| 256 | 0 | 0.4148 | 0.4074 | 0.4188 | no | no | - |
| 256 | 1 | 0.4162 | 0.4114 | 0.4123 | no | no | - |
<!-- generated by scripts/published_tables.py collapses il8: end -->

<!-- generated by scripts/published_tables.py bands il8: start -->
### M3: the count before any rescaling, and the two ways of scoring at exactly K

"As fitted": the bands as calibrated on the unmodified model, every layer masked at once (and, for (C), as the correction was trained). "Each layer at K": one factor a layer on the band widths (the brief's rule for this arm; the benchmarks are scored there). "Total at K": one common factor, the routine every other threshold arm is scored by.

| Neurons a layer | Arm | Seed | Count as fitted, a layer (smallest to largest layer) | KL as fitted | KL, each layer at K | KL, total at K | Common factor |
|---|---|---|---|---|---|---|---|
| 32 | M3 (P) | 42 | 217.9 (1.1 to 2274.4) | 7.0001 | 6.7826 | 7.6187 | 1.395 |
| 32 | M3 (C) | 42 | 198.2 (32.1 to 1335.2) | 0.7589 | 1.1561 | 1.7888 | 2.076 |
| 64 | M3 (P) | 42 | 240.0 (1.5 to 2263.3) | 6.8654 | 6.5625 | 7.0693 | 1.320 |
| 64 | M3 (C) | 42 | 324.7 (63.7 to 2463.9) | 0.6365 | 0.9573 | 1.4665 | 2.038 |
| 128 | M3 (P) | 42 | 274.4 (3.0 to 2281.8) | 6.7182 | 6.4001 | 6.8386 | 1.197 |
| 128 | M3 (C) | 42 | 502.4 (127.0 to 2946.8) | 0.5120 | 0.7761 | 1.0250 | 1.879 |
| 256 | M3 (P) | 42 | 334.3 (7.0 to 2324.8) | 6.4124 | 6.0611 | 6.5435 | 1.112 |
| 256 | M3 (C) | 42 | 848.1 (253.6 to 4360.4) | 0.4316 | 0.6566 | 0.8335 | 1.800 |

On the unmodified model's calibration tokens (the check of the fit):

| Neurons a layer | Calibration tokens | Values beyond each edge | A neuron's kept share over the share asked for, lowest and highest | A layer's count, lowest and highest |
|---|---|---|---|---|
| 32 | 127,500 | 166 | 0.4789, 0.9999 | 31.45, 31.80 |
| 64 | 127,500 | 332 | 0.4834, 0.9999 | 63.05, 63.62 |
| 128 | 127,500 | 664 | 0.4834, 0.9999 | 126.41, 127.29 |
| 256 | 127,500 | 1,328 | 0.4751, 0.9999 | 253.41, 254.65 |
<!-- generated by scripts/published_tables.py bands il8: end -->

## Other reconstruction-based references

- Top-k with the correction trained as published, with a reconstruction term beside the KL. Against our tuned top-k baseline it is 1.0% lower at 64 neurons on Qwen3-0.6B, and 2.0%, 4.8% and 10.7% higher at the other three settings tested (three seeds). Our baseline is therefore at least as strong as the published recipe. The reconstruction term halves the single-layer reconstruction error (0.234 against 0.469) without lowering the KL.
- Public transcoders (circuit-tracer), with every MLP replaced and no error term: 8.6 nats on Qwen3-0.6B and 11.7 on Qwen3-1.7B, at 45 and 20 active features per layer, with benchmark accuracy at chance. Our three arms at 32 neurons per layer are at 0.46 to 0.72 nats. Replacing a single layer with its transcoder costs 0.04 to 1.3 nats for most layers and 1.2 to 4.6 for each of the first three. These dictionaries were trained on reconstruction at each layer separately.
- Public sparse autoencoders (Qwen-Scope) on Qwen3-1.7B-Base, replacing the residual stream at one site at a time: 0.18 to 1.57 nats. This is a reference only, since it is a different checkpoint and a single site.

## Downstream tasks

On Qwen3-0.6B and Qwen3-1.7B (three seeds):

- At equal count the method is ahead of both baselines in every seed on every text measure (KL, loss increase and top-1 agreement, on the test text and on WikiText-103) and ahead or level on most task measures.
- At equal KL the order turns. Against top-k the method is slightly behind in every seed on agreement with the original model on ARC-Easy, HellaSwag and MMLU, on the IOI logit difference, on top-1 agreement and on the median per-token KL. It is ahead on the 99th percentile of per-token KL. Most of these differences are 0.5 to 2 points, about one sampling error of a single evaluation.
- Sparse probing on 113 datasets does not separate the three arms. The method is ahead of both baselines at 128 neurons with five probe units on both models (by 0.005 to 0.009 AUC), behind top-k at 64 neurons on Qwen3-1.7B (by 0.005 to 0.011), and level elsewhere.
- In a circuit evaluation on MIB tasks (Qwen2.5-0.5B), the method's ranking of neurons is more faithful than both baselines' on IOI and less faithful than top-k's on MCQA. Attribution patching is more faithful than any of the three masks on both tasks.

On Qwen3-8B and Qwen3-14B, at equal count only (agreement with the original model's answers, mean of three seeds, top-k / tracked cut-off / method):

| Model | Neurons per layer | ARC-Easy | HellaSwag | MMLU |
|---|---|---|---|---|
| Qwen3-8B | 32 | 0.710 / 0.720 / 0.730 | 0.648 / 0.668 / 0.687 | 0.317 / 0.312 / 0.353 |
| Qwen3-8B | 64 | 0.752 / 0.765 / 0.780 | 0.710 / 0.724 / 0.737 | 0.380 / 0.427 / 0.398 |
| Qwen3-8B | 128 | 0.793 / 0.809 / 0.808 | 0.760 / 0.776 / 0.781 | 0.448 / 0.461 / 0.478 |
| Qwen3-8B | 256 | 0.824 / 0.832 / 0.832 | 0.803 / 0.816 / 0.814 | 0.505 / 0.526 / 0.516 |
| Qwen3-14B | 32 | 0.734 / 0.756 / 0.766 | 0.679 / 0.687 / 0.711 | 0.376 / 0.368 / 0.395 |
| Qwen3-14B | 64 | 0.784 / 0.791 / 0.798 | 0.736 / 0.745 / 0.762 | 0.431 / 0.460 / 0.470 |
| Qwen3-14B | 128 | 0.815 / 0.826 / 0.832 | 0.790 / 0.804 / 0.809 | 0.516 / 0.529 / 0.532 |
| Qwen3-14B | 256 | 0.844 / 0.852 / 0.851 | 0.833 / 0.849 / 0.846 | 0.591 / 0.601 / 0.619 |

- Against top-k the method is ahead in every seed in 22 of the 24 benchmark comparisons (three benchmarks, four budgets, two models), by 0.7 to 3.9 points on the mean. The other two are mixed across seeds. On top-1 agreement, KL on WikiText-103 and the median per-token KL it is ahead of both baselines in every seed in all eight cells.
- Against the tracked cut-off it is ahead in every seed in 9 of the 24 comparisons, behind in every seed in two (MMLU on Qwen3-8B at 64 and at 256 neurons) and mixed in 13.
- The IOI logit difference is mixed across seeds against both baselines in every cell but one (ahead of top-k in every seed on Qwen3-14B at 256 neurons). The MCQA measure is not usable on these two models: the original Qwen3-14B's own logit difference is only 0.34, and the sparse Qwen3-8B models keep less than a fifth of theirs under every arm.
- These comparisons are at equal count, where the method also has the lower KL. On the small models the same advantage did not survive matching the KL, so this is not yet evidence of a benefit beyond KL. All four budgets are now in for the large models, so the equal-KL comparison can be made there by interpolation. It has not been done yet.

## What is missing: a downstream task that shows the benefit

What the evidence supports today is a statement about fidelity: a lower KL at a given number of neurons, or the same KL with 28% to 40% fewer neurons. We have no result showing that the learned mask is better for something a user of the sparse model does with it. Probing does not separate the arms, the circuit evaluation is split, and task agreement at matched KL is level or slightly behind top-k. Reviewers will ask for this, and the paper's claim is limited to KL until we have it.

Two measured facts may help choose a task. The method lowers the KL mostly on the hardest tokens: at equal KL it is ahead on the 99th percentile of per-token KL and behind on the median. And its advantage is largest when read as a saving in neurons at fixed fidelity.

Three directions follow from these. None has been run.

1. A task where the size of the sparse model matters at fixed fidelity, for example attribution graphs or circuits built on the kept neurons, compared at matched KL where the method keeps 28% to 40% fewer neurons.
2. A task that is sensitive to the worst tokens more than to the average, such as multi-step or long-form generation, where one badly wrong prediction can derail the output.
3. A direct evaluation of whether the neurons the method keeps are easier to interpret than those top-k keeps. We have not evaluated this at all.

We would like your view on which of these, or which other task, is the most convincing to pursue.

## Status

- The cluster job for Qwen3-8B and Qwen3-14B (72 runs, each followed by the downstream evaluation) finished on 11 December: all 72 runs done, none failed, and no code was changed on the cluster. Every setting has three seeds.
- A paper draft exists on the ACL template. Its large-model section is written on one seed and still has to be redone on these three-seed results. The main text is over the page limit and has no conclusion yet.

## Sources

| Numbers | Where |
|---|---|
| Qwen3-0.6B and Qwen3-1.7B, the reconstruction references, small-model downstream tasks, probing, circuits | `plans/archive/2026-11-27-improvement-loop-report.md` and the reports in `reports/archive/` |
| Qwen3-8B and Qwen3-14B KL and downstream tasks | `final.json` and `behaviour.json` of the 72 runs in the private dataset `lsae-cluster` (commit `b92ec75`, uploaded 11 December) |
| Published baselines on Qwen3-0.6B (14 December) | `final.json` and `behaviour.json` of the `il06-topk-distil-*`, `il06-topk-rcorr-rank1-*`, `il06-band-*` and `il06-topk-alone-ck-*` runs and `runs/published-clt-qwen3-0.6b-base/`; tables by `scripts/published_tables.py`; task and state in `plans/2026-12-13-published-baselines*.md` |
| Published baselines on Qwen3-1.7B and Qwen3-8B (15 December) | `final.json` and `behaviour.json` of the `il17-` and `il8-` runs named `topk-distil`, `topk-rcorr-rank1`, `band-*` and `topk-alone-ck`, and `runs/published-clt-qwen3-1.7b-base/`; run on Fir from `/scratch/liraymo6/lsae`; tables by `scripts/published_tables.py --test il17` and `--test il8` |

## Appendix A: the full improvement-loop report (27 November to 9 December)

Reproduced whole from `plans/archive/2026-11-27-improvement-loop-report.md`, so that every earlier table and caveat is in this document. Its headings are one level lower here. Two things in it are superseded by the sections above: its Qwen3-8B and Qwen3-14B results are on one seed and partly without clipping, and its statement that top-k had not run clipped on the large models no longer holds.

## Learned neuron mask + trained correction against top-k + trained correction: final report

One report for the whole improvement loop (27 Nov to 7 Dec 2026) on Qwen3-0.6B, Qwen3-1.7B, Qwen2.5-0.5B and
Qwen3-8B: the
method, every result, the evaluations beyond KL, the caveats and the cost. It stands alone; the round log
([2026-11-27-improvement-loop-log.md](2026-11-27-improvement-loop-log.md)) and each run's digest and postmortem
([runs/INDEX.md](../runs/INDEX.md)) are the evidence behind it. Every table under "Results" is generated from
`runs/` by `scripts/improve_tables.py`; the brief and its two amendments are in
[2026-11-27-improvement-loop.md](2026-11-27-improvement-loop.md).

Last updated 8 Dec 2026. Nothing is running; no machine is rented. Three parts were added after the loop closed, each
in its own section before the cross-run table: the fixed-KL comparison and task behaviour (3 to 4 Dec), Qwen3-8B
from the co-author's cluster (5 to 7 Dec), and the repair of the count control on that model (7 to 8 Dec).

### Outcome

The method gives a lower KL than both baselines in every seed, at every count (32, 64, 128 and 256 neurons a
layer), on both Qwen3 models. Under the pass rule (lower in every seed and at least 15% lower on average, three
seeds) it **beats top-k with the trained correction at three of the eight settings**: 32 and 64 a layer on
Qwen3-0.6B (16.5% and 15.7% lower) and 64 a layer on Qwen3-1.7B (16.4%). At 128 a layer it is 13.9% and 13.6%
lower, and at the remaining settings 11% to 12%. It **does not beat the second baseline anywhere**: an untrained
per-layer cut-off whose count is free to vary by token (2% to 12% lower). So the method is **not done** as
Amendment 1 defines it (which needs 64 and 128 on both models). It is reported as it is; the form was frozen
after round 6 and not tuned further.

**On Qwen3-8B (added 7 Dec) the result does not carry over as configured.** With nothing tuned on that model, the
method does not beat top-k (6.0% lower at 128 a layer; at 64 a layer two seeds 1% and 9% lower and one collapsed) and
is not lower on average than the tracked cut-off, which is the best arm there at every count (4.5% to 8.1% below top-k). The cause
is the count control: the method's runs overshoot early and end 11% to 25% under their budget, so they are scored at a
count they did not train at. At the count it trained at, the method is 5% to 8% below top-k and level with the cut-off.
Details in "Qwen3-8B on the co-author's cluster".

**Repaired on 8 Dec with one change (one seed).** The cause was found in the cluster runs' own logs: the count triples
within 50 updates while the thresholds are still at 1, because the correction's first updates enlarge the activations
and the method's cut-offs are fixed at calibration. With each layer's cut-off following the batch (the tracked
baseline's own setting, nothing tuned) the count holds at K on Qwen3-8B and the method is 11.6% and 12.7% below top-k
at 64 and 128 a layer and 7.1% and 2.5% below the tracked cut-off (seed 42; the 64 run scored as trained at 1.001 K).
On Qwen3-0.6B and Qwen3-1.7B the same change moves the validation KL by +1.3% and -1.5% (64 a layer, seed 42), inside
their noise. The three-seed tables of this report are of the method without this change. Details in "The count
control repaired".

**Qwen3-14B added, and both large models in one recipe (9 Dec; one seed a cell).** Qwen3-14B now fits an 80 GB card
and trains without incident once every arm's gradient norm is clipped; on seed 42 the method is 5.8% and 8.4% below
the tracked cut-off at 64 and 128 a layer. On Qwen3-8B the same recipe reproduces the method's result at 128 a
layer, and the seed that collapsed at 64 a layer now holds its budget and is 10.5% and 6.4% below the first-recipe
top-k and tracked cut-off of its seed. Top-k has not run clipped on either model, and its unclipped Qwen3-8B runs
were mostly unstable, so the leads over top-k above are probably overstated (expect 8% to 10%). The full tables for
both models (72 runs with downstream tasks) are the cluster's. Details in "Qwen3-8B and Qwen3-14B in one stable
recipe".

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

### The method in ten lines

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

### Mechanism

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

### Results

Generated; test KL. Mask arms keep K neurons a token on average over tokens; top-k keeps the same count at every token.

#### The pass rule (lower in every seed and at least 15% lower on average), three seeds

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

#### Every arm at every setting

Test KL, mean over the seeds run (the seeds in brackets). Trained numbers: what the optimiser updates.

##### Qwen3-0.6B (40,000 contexts)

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

##### Qwen3-1.7B (20,000 contexts)

| Arm | Trained numbers | 32 a layer (0.52%) | 64 a layer (1.04%) | 128 a layer (2.08%) | 256 a layer (4.17%) |
|---|---|---|---|---|---|
| Top-k + trained correction (same count at every token) | 234,938,368 | 0.7188 [42, 0, 1] | 0.5632 [42, 0, 1] | 0.4093 [42, 0, 1] | 0.2956 [42, 0, 1] |
| Cut-off per layer, untrained, kept calibrated + trained correction | 234,938,368 | 0.6779 [42, 0, 1] | 0.5331 [42, 0, 1] | 0.3727 [42, 0, 1] | 0.2664 [42, 0, 1] |
| The method: per-neuron thresholds in the layer's cut-off + trained correction | 235,110,400 | 0.6326 [42, 0, 1] | 0.4707 [42, 0, 1] | 0.3537 [42, 0, 1] | 0.2600 [42, 0, 1] |
| The method with the correction at 1e-4 (Qwen3-1.7B) | 235,110,400 | not run | 0.4997 [42, 0, 1] | 0.4095 [42] | not run |
| Earlier joint arm (thresholds in each neuron's own scale) | 235,110,400 | not run | 0.5359 [42] | 0.3893 [42] | not run |
| Cut-off per layer, calibrated once (count drifts) | 234,938,368 | not run | 0.5785 [42] | 0.3957 [42] | not run |
| The method without the correction | 172,032 | not run | 1.2174 [42] | 0.8119 [42] | not run |

#### Remove-one ablation (seed 42; the change against the method in brackets)

| Removed | Qwen3-0.6B, 64 | Qwen3-0.6B, 128 | Qwen3-1.7B, 64 | Qwen3-1.7B, 128 |
|---|---|---|---|---|
| Nothing (the method) | 0.3573 | 0.2823 | 0.4726 | 0.3498 |
| The thresholds' training (the cut-off baseline) | 0.3964 (+10.9%) | 0.3053 (+8.2%) | 0.5191 (+9.8%) | 0.3699 (+5.8%) |
| The cut-off units (earlier joint arm) | 0.3769 (+5.5%) | 0.2985 (+5.7%) | 0.5359 (+13.4%) | 0.3893 (+11.3%) |
| Kernel width 0.5 (back to 0.2) | 0.3570 (-0.1%) | 0.2872 (+1.8%) | not run | not run |
| The correction | 0.9546 (+167.1%) | 0.6404 (+126.9%) | 1.2174 (+157.6%) | 0.8119 (+132.1%) |

#### 160,000 contexts at 128 a layer (seed 42)

| Model | Arm | Short run (contexts) | 160,000 contexts | Against top-k at 160,000 |
|---|---|---|---|---|
| Qwen3-0.6B | The method | 0.2823 (40,000) | 0.2339 | -13.3% |
| Qwen3-0.6B | Top-k + trained correction | 0.3303 (40,000) | 0.2698 | - |
| Qwen3-0.6B | Cut-off, kept calibrated | 0.3058 (40,000) | 0.2585 | -4.2% |
| Qwen3-1.7B | The method | 0.3498 (20,000) | 0.2694 | -14.1% |
| Qwen3-1.7B | Top-k + trained correction | 0.4063 (20,000) | 0.3137 | - |

At 64 a layer on Qwen3-0.6B (round 5, kernel width 0.2): the method 0.2929 against top-k's 0.3491 at 160,000 contexts, -16.1%; at 40,000 contexts 0.3570 against 0.4282, -16.6%.

#### The best form with the same count at every token (Qwen3-0.6B, 64 a layer, seed 42)

| Arm | Trained numbers | Test KL |
|---|---|---|
| Top-k + trained correction, 40,000 contexts | 58,748,928 | 0.4282 |
| Learned split of K across layers (one shift a layer), 40,000 contexts | 58,748,956 | 0.4177 |
| Top-k + trained correction, continued 40,000 more contexts | 58,748,928 | 0.3984 |
| Learned split, from the same start, continued | 58,748,956 | 0.3839 |
| Learned split and a trained scale per neuron, from the same start, continued | 58,834,972 | 0.3740 |

#### Behaviour with every MLP replaced at once (the first method of `sound-evaluation-methods-2026.md`)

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

##### The count needed for a fixed KL (seed 42; interpolated on the logarithm of the count between the four counts run)

| Model | KL target | Top-k + correction | Cut-off + correction | The method |
|---|---|---|---|---|
| Qwen3-0.6B | 0.3 | 167 a layer | 134 a layer | 107 a layer |
| Qwen3-0.6B | 0.4 | 77 a layer | 62 a layer | 46 a layer |
| Qwen3-0.6B | 0.5 | 40 a layer | 34 a layer | outside the counts run |
| Qwen3-1.7B | 0.4 | 132 a layer | 109 a layer | 94 a layer |
| Qwen3-1.7B | 0.5 | 79 a layer | 69 a layer | 56 a layer |
| Qwen3-1.7B | 0.6 | 50 a layer | 43 a layer | 36 a layer |

Not in these tables because no run recorded them: loss recovered (it needs the loss with every MLP ablated, which was not scored), and a second scoring text.

#### Sparse probing on the 113 binary datasets (the second method of `sound-evaluation-methods-2026.md`)

`sae-probes`' datasets; units are all MLP neurons of the sparse model at the last token (contexts cut to their last 256 tokens; the benchmark uses up to 1,024); the k units with the largest gap in class means on the training split, an L1 logistic regression on them, test AUC averaged over the datasets. Mean over three seeds, with the lowest and highest seed. The control is the same probe on k units drawn at random (one draw). The unmasked model is the reference with no sparsification. The audit's smallest reliable gap for one seed is 0.004 at k = 1 and 0.008 at k = 5.

##### Qwen3-0.6B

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

##### Qwen3-1.7B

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

#### Does the method probe better with more neurons kept? Qwen3-1.7B at 256 and 512 a layer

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

#### Circuit faithfulness on MIB's tasks, Qwen2.5-0.5B, circuits of MLP hidden neurons (the third method)

MIB's data, metric (logit of the clean answer less the counterfactual's answer at the last token), ablation (outside the circuit, the activation on the counterfactual prompt at every position), ten sizes and areas, on its public test split; rankings made on its training rows only. **Not comparable with MIB's published scores:** a circuit here is one fixed set of MLP hidden neurons (116,736 in all, attention never ablated, a size is a share of MLP neurons), where MIB's circuits are edges between attention heads and MLPs. CPR: area under the faithfulness curve, read from the ranking by signed score (higher is better). CMD: area between the curve and 1, from the ranking by absolute score (lower is better; 0 is a circuit that restores the model's behaviour exactly at every size). A mask's ranking is how often it keeps a neuron on the task's clean prompts.

##### Indirect object identification (1000 test examples; rankings from 1000 training examples)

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

##### Multiple-choice question answering (50 test examples; rankings from 110 training examples)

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

#### Qwen2.5-0.5B: the three arms as trained for the circuit evaluation (test KL; no rate tuned on this model)

| Neurons a layer | Seed | Top-k + correction | Cut-off + correction | The method | Against top-k | Against the cut-off |
|---|---|---|---|---|---|---|
| 64 | 42 | 0.6965 | 0.6430 | 0.5699 | -18.2% | -11.4% |
| 64 | 0 | 0.6773 | 0.6515 | 0.5729 | -15.4% | -12.1% |
| 64 | 1 | 0.7029 | 0.6384 | 0.5952 | -15.3% | -6.8% |
| 128 | 42 | 0.5160 | 0.4922 | 0.4426 | -14.2% | -10.1% |

### Fixed-KL comparison and task behaviour (3 Dec 2026)

Brief: [2026-12-03-fixed-kl-and-task-behaviour.md](2026-12-03-fixed-kl-and-task-behaviour.md); round log:
[2026-12-03-fixed-kl-and-task-behaviour-log.md](2026-12-03-fixed-kl-and-task-behaviour-log.md). The method was not
changed. Every table below is generated from `runs/` by `scripts/fixedkl_tables.py`. Mask arms keep K neurons a token
on average over tokens; top-k keeps the same count at every token.

#### Summary

**Active neurons to reach a reference's KL.** To match tuned top-k + trained correction, the method needs 38 and 85
neurons a layer on Qwen3-0.6B (where top-k uses 64 and 128) and 43 and 92 on Qwen3-1.7B: 0.60, 0.66, 0.67 and 0.72
times the count (on average over tokens; ranges over seeds in the table). Top-k + trained correction run as its paper
describes is not a stronger comparator (three seeds, its better form at each setting): 1.0% below our tuned version at
64 a layer on Qwen3-0.6B (lower in every seed, inside the 2.9% noise line; against it the method is still 15.1% lower,
every seed lower), level at 128 (+2.0%) and on Qwen3-1.7B at 64 (+4.8%), and worse at 128 on Qwen3-1.7B (+10.7%).
Trained four times longer it is 9% worse (one seed), because it has no learning-rate decay. Against the
public dictionaries no count of ours is close. The circuit-tracer transcoders with every MLP replaced give KL 8.6
(Qwen3-0.6B) and 11.7 nats (Qwen3-1.7B) at 45 and 20 active features a layer, with benchmarks at chance; our arms at
32 a layer give 0.46 to 0.72. Their first three layers dominate (single-layer FVU near or above 1); putting <|endoftext|> before every context, as
circuit-tracer's tokenisation does, makes them slightly worse (8.9 and 12.2). The Qwen-Scope
SAEs, one site at a time on the Base checkpoint, are a reference only (KL 0.18 to 1.57).

**Equal KL does not give equal task behaviour.** At equal count the method is ahead of both baselines on every text
measure in every seed (KL, loss increase, top-1 agreement, on the test rows and on WikiText-103), and ahead or level on
most task measures. At equal KL the order turns: against top-k, the method is slightly behind in every seed on most
task-agreement measures (ARC-Easy, HellaSwag and MMLU agreement with the unmodified model; IOI's logit difference; top-1
agreement; the median per-token KL). It is ahead on the 99th percentile of per-token KL, and on Qwen3-1.7B on the second text's KL and loss. Most of these differences are
0.5 to 2 points, about one sampling error of a single evaluation. MCQA's is larger (the method keeps 0.25 to 0.57 of
the logit difference against top-k's 0.61 to 1.11) but MCQA is noisy. The method lowers the KL mostly by shrinking the
worst tokens' divergence; at equal KL that leaves the typical token slightly worse off. A KL-matched comparison is
therefore no stronger for the method than the equal-count one, and its task behaviour is at best level with top-k's.

**Per token.** For both mask arms the tokens given the most neurons are the hardest: the median KL in the top decile of
the count is 1.4 (cut-off) to 2.1 (the method) times that of the bottom decile.

**The constraint turned round works.** The frozen form, told to minimise its count subject to KL at or under the
comparator's, with one controller design and no tuning, met the target on 8 of 12 runs (both models, both targets,
three seeds each). Its count landed within 10% of the count step 2 interpolates from separately trained runs in 11 of
12: on Qwen3-0.6B 41.5 to 43.2 a layer against 39.5 at the 64 target and 90.8 to 95.6 against 83.2 at the 128 target;
on Qwen3-1.7B 45.1 to 46.8 against 46.0 and 89.1 to 93.5 against 94.5. The four misses are on the validation KL by
2.1% to 2.5% (one also on the count, +15%).

**Probing.** With the correction at 1e-4 (the brief's frozen rate) instead of 3e-5, the method on Qwen3-1.7B at 64 a
layer probes above the 3e-5 method in every seed at every probe size, and above top-k in every seed at k = 1 and 5
(level at k = 16; level against the cut-off at k = 5 and 16). The margins over top-k at k = 5 are small (+0.007,
+0.004, +0.000; under the earlier probing rule's 1.6 seed SDs). The earlier deficit at 64 a layer on Qwen3-1.7B went
with the slower correction.

Cost: $31.94 of the $40 cap. Nothing is running.

#### Checkpoints

Our arms use `Qwen/Qwen3-0.6B` and `Qwen/Qwen3-1.7B` (the post-trained checkpoints). The transcoders
(`mwhanna/qwen3-{0.6b,1.7b}-transcoders-lowl0`) were trained on the same checkpoints. The Qwen-Scope SAEs
(`Qwen/SAE-Res-Qwen3-1.7B-Base-W32K-L0_{50,100}`) were trained on `Qwen/Qwen3-1.7B-Base`; they are run on Base and
labelled "across checkpoints". No arm was trained on Base.

<!-- generated by scripts/fixedkl_tables.py: start -->

#### Active neurons a layer needed to reach a reference's KL

Test KL. Mask arms keep K neurons a token on average over tokens; top-k keeps the same count at every token. Each cell is the count at which the arm's three-seed mean curve reaches the target, interpolated linearly in KL against the logarithm of the count between the counts run (32, 64, 128, 256 a layer); in brackets the range over the three seeds, each seed's own curve interpolated the same way. "Outside the counts run" is not extrapolated.

| Model | Reference | Target KL | Top-k + trained correction (tuned; same count at every token) | Tracked cut-off + trained correction | The method | The method against tuned top-k |
|---|---|---|---|---|---|---|
| Qwen3-0.6B | Tuned top-k + trained correction at 64 a layer | 0.4310 | 64 (63 to 65) | 53 (52 to 55) | 38 (37 to 40) | 0.60 times the count |
| Qwen3-0.6B | Tuned top-k + trained correction at 128 a layer | 0.3317 | 128 (125 to 133) | 106 (105 to 107) | 85 (81 to 91) | 0.66 times the count |
| Qwen3-0.6B | Published top-k, re-mixing and offset at 64 a layer (seed 42) | 0.4941 | 44 (43 to 44) | 36 (36 to 37) | outside the counts run | - |
| Qwen3-0.6B | Published top-k, re-mixing, bypass and offset at 64 a layer (seed 42) | 0.4267 | 66 (65 to 67) | 55 (53 to 56) | 40 (39 to 42) | 0.60 times the count |
| Qwen3-0.6B | Published top-k, re-mixing and offset at 128 a layer (seed 42) | 0.3636 | 102 (101 to 105) | 84 (82 to 86) | 64 (61 to 70) | 0.62 times the count |
| Qwen3-0.6B | Published top-k, re-mixing, bypass and offset at 128 a layer (seed 42) | 0.3373 | 123 (121 to 127) | 102 (100 to 103) | 81 (77 to 86) | 0.66 times the count |
| Qwen3-0.6B | Transcoders mwhanna/qwen3-0.6b-transcoders-lowl0 as released (1248 active features a token, 44.6 a layer) | 8.5959 | outside the counts run | outside the counts run | outside the counts run | - |
| Qwen3-1.7B | Tuned top-k + trained correction at 64 a layer | 0.5632 | 64 (60 to 67) | 55 (52 to 58) | 43 (43 to 43) | 0.67 times the count |
| Qwen3-1.7B | Tuned top-k + trained correction at 128 a layer | 0.4093 | 128 (126 to 134) | 109 (107 to 111) | 92 (90 to 95) | 0.72 times the count |
| Qwen3-1.7B | Published top-k, re-mixing and offset at 64 a layer (seed 42) | 0.5898 | 57 (53 to 59) | 49 (46 to 51) | 38 (38 to 39) | 0.68 times the count |
| Qwen3-1.7B | Published top-k, re-mixing, bypass and offset at 64 a layer (seed 42) | 0.6036 | 53 (50 to 56) | 46 (44 to 47) | 36 (36 to 37) | 0.68 times the count |
| Qwen3-1.7B | Published top-k, re-mixing and offset at 128 a layer (seed 42) | 0.4535 | 105 (102 to 109) | 90 (87 to 92) | 71 (68 to 73) | 0.68 times the count |
| Qwen3-1.7B | Published top-k, re-mixing, bypass and offset at 128 a layer (seed 42) | 0.4920 | 88 (84 to 92) | 76 (73 to 79) | 58 (57 to 60) | 0.66 times the count |
| Qwen3-1.7B | Transcoders mwhanna/qwen3-1.7b-transcoders-lowl0 as released (570 active features a token, 20.4 a layer) | 11.7012 | outside the counts run | outside the counts run | outside the counts run | - |

The three-seed test means the curves are made from:

| Model | Arm | 32 a layer | 64 a layer | 128 a layer | 256 a layer |
|---|---|---|---|---|---|
| Qwen3-0.6B | Top-k + trained correction (tuned; same count at every token) | 0.5455 | 0.4310 | 0.3317 | 0.2539 |
| Qwen3-0.6B | Tracked cut-off + trained correction | 0.5135 | 0.4012 | 0.3060 | 0.2345 |
| Qwen3-0.6B | The method | 0.4557 | 0.3632 | 0.2856 | 0.2252 |
| Qwen3-1.7B | Top-k + trained correction (tuned; same count at every token) | 0.7188 | 0.5632 | 0.4093 | 0.2956 |
| Qwen3-1.7B | Tracked cut-off + trained correction | 0.6779 | 0.5331 | 0.3727 | 0.2664 |
| Qwen3-1.7B | The method | 0.6326 | 0.4707 | 0.3537 | 0.2600 |

#### Top-k + trained correction as published (step 4), seed 42

Validation KL at exactly K (what is chosen on) and test KL; both arms keep the same count at every token. The FVU is the training loss's mean per-layer term over the last 10% of logged steps (the tuned baseline does not train on it). The comparator at each count is the lower validation KL of the published forms and the tuned baseline; the published version replaces it only if lower by more than the one-seed noise line (4.3% on Qwen3-0.6B, 14% on Qwen3-1.7B).

| Model | Neurons a layer | Arm | Validation KL | Test KL | Against tuned, validation | FVU (training, last 10%) | KL weight (last 10%) |
|---|---|---|---|---|---|---|---|
| Qwen3-0.6B | 64 | Tuned top-k + trained correction | 0.4304 | 0.4282 | - | - | - |
| Qwen3-0.6B | 64 | Published top-k, re-mixing and offset | 0.4970 | 0.4941 | +15.5% | 0.351 | 0.712 |
| Qwen3-0.6B | 64 | Published top-k, re-mixing, bypass and offset | 0.4277 | 0.4267 | -0.6% | 0.234 | 0.553 |
| Qwen3-0.6B | 64 | Reading | Published top-k, re-mixing, bypass and offset is the comparator (lower, but within the one-seed noise line) | | | | |
| Qwen3-0.6B | 128 | Tuned top-k + trained correction | 0.3339 | 0.3303 | - | - | - |
| Qwen3-0.6B | 128 | Published top-k, re-mixing and offset | 0.3663 | 0.3636 | +9.7% | 0.262 | 0.724 |
| Qwen3-0.6B | 128 | Published top-k, re-mixing, bypass and offset | 0.3404 | 0.3373 | +1.9% | 0.182 | 0.544 |
| Qwen3-0.6B | 128 | Reading | tuned top-k stays the comparator | | | | |
| Qwen3-1.7B | 64 | Tuned top-k + trained correction | 0.5480 | 0.5475 | - | - | - |
| Qwen3-1.7B | 64 | Published top-k, re-mixing and offset | 0.5910 | 0.5898 | +7.9% | 0.391 | 0.677 |
| Qwen3-1.7B | 64 | Published top-k, re-mixing, bypass and offset | 0.6029 | 0.6036 | +10.0% | 0.307 | 0.519 |
| Qwen3-1.7B | 64 | Reading | tuned top-k stays the comparator | | | | |
| Qwen3-1.7B | 128 | Tuned top-k + trained correction | 0.4049 | 0.4063 | - | - | - |
| Qwen3-1.7B | 128 | Published top-k, re-mixing and offset | 0.4524 | 0.4535 | +11.7% | 0.310 | 0.703 |
| Qwen3-1.7B | 128 | Published top-k, re-mixing, bypass and offset | 0.4926 | 0.4920 | +21.7% | 0.247 | 0.514 |
| Qwen3-1.7B | 128 | Reading | tuned top-k stays the comparator | | | | |

Three seeds of the published form that did better on seed 42, against tuned top-k on the same seed (validation KL at K). Read against the brief's three-seed noise lines (2.9% on Qwen3-0.6B, 9.4% on Qwen3-1.7B).

| Model | Neurons a layer | Published form | Published, by seed (42, 0, 1) | Tuned top-k, by seed | Difference, by seed | Mean difference | Reading |
|---|---|---|---|---|---|---|---|
| Qwen3-0.6B | 64 | Published top-k, re-mixing, bypass and offset | 0.4277, 0.4294, 0.4297 | 0.4304, 0.4337, 0.4357 | -0.6%, -1.0%, -1.4% | -1.0% | level (inside the noise line) |
| Qwen3-0.6B | 128 | Published top-k, re-mixing, bypass and offset | 0.3404, 0.3400, 0.3415 | 0.3339, 0.3379, 0.3302 | +1.9%, +0.6%, +3.4% | +2.0% | level (inside the noise line) |
| Qwen3-1.7B | 64 | Published top-k, re-mixing and offset | 0.5910, 0.5902, 0.5914 | 0.5480, 0.5739, 0.5688 | +7.9%, +2.8%, +4.0% | +4.8% | level (inside the noise line) |
| Qwen3-1.7B | 128 | Published top-k, re-mixing and offset | 0.4524, 0.4528, 0.4543 | 0.4049, 0.4209, 0.4026 | +11.7%, +7.6%, +12.9% | +10.7% | tuned stronger (higher by more than the noise line) |

At 160,000 contexts, Qwen3-0.6B, 64 a layer: the published bypass form 0.3831 validation, 0.3831 test; tuned top-k 0.3510 and 0.3491.

#### The public dictionaries as released (step 3)

Our test rows (41,000 to 43,000 of the OpenWebText token file, the first position of each context not scored). Transcoders replace every MLP at once with no error term; a feature is active when its ReLU output is above zero. Reconstruction error: each layer's FVU with that layer alone replaced, on the unmodified model's MLP input (first 64 test contexts).

| Model | Transcoders | Features a layer | Active features a token (all layers) | a layer, mean (lowest to highest layer) | KL | Loss increase | Top-1 agreement | Reconstruction error, mean (lowest to highest layer) |
|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B | mwhanna/qwen3-0.6b-transcoders-lowl0 | 163,840 | 1248 | 44.6 (3.3 to 160.1) | 8.5959 | 8.2568 | 0.022 | 0.583 (0.320 to 1.242) |
| Qwen3-0.6B | the same, with <\|endoftext\|> before every context | 163,840 | 2447 | 87.4 (5.7 to 882.8) | 8.8572 | 8.4755 | 0.009 | 0.813 (0.319 to 7.502) |
| Qwen3-1.7B | mwhanna/qwen3-1.7b-transcoders-lowl0 | 163,840 | 570 | 20.4 (0.9 to 80.8) | 11.7012 | 11.6546 | 0.031 | 0.511 (0.278 to 1.227) |
| Qwen3-1.7B | the same, with <\|endoftext\|> before every context | 163,840 | 849 | 30.3 (0.9 to 307.9) | 12.2346 | 12.2445 | 0.026 | 0.544 (0.286 to 2.264) |

Diagnostic: KL with one layer's MLP replaced by its transcoder and the others left as they are (first 64 test contexts), `scripts/transcoder_single_layer.py`.

| Model | Mean over layers | Layer 0 | Layer 1 | Layer 2 | Sum over layers 3 to 27 | Highest of layers 3 to 27 |
|---|---|---|---|---|---|---|
| Qwen3-0.6B | 0.524 | 2.938 | 1.197 | 4.126 | 6.40 | 1.070 |
| Qwen3-0.6B, with <\|endoftext\|> first | 0.688 | 4.251 | 3.934 | 4.092 | 6.98 | 1.145 |
| Qwen3-1.7B | 0.630 | 3.356 | 4.306 | 4.635 | 5.35 | 1.301 |
| Qwen3-1.7B, with <\|endoftext\|> first | 0.726 | 5.119 | 4.620 | 4.828 | 5.77 | 1.364 |

Qwen-Scope SAEs on Qwen3-1.7B-Base, **a reference only, across checkpoints**: they were trained on the Base checkpoint and are measured against it; each replaces the residual stream after one layer (no error term), where our arms replace every MLP of the post-trained checkpoint.

| SAE | Layer (depth) | Active features a token | KL | Loss increase | Top-1 agreement |
|---|---|---|---|---|---|
| Qwen/SAE-Res-Qwen3-1.7B-Base-W32K-L0_50 | 7 (25%) | 50.0 | 1.5699 | 1.5496 | 0.438 |
| Qwen/SAE-Res-Qwen3-1.7B-Base-W32K-L0_50 | 14 (50%) | 50.0 | 1.0708 | 1.0510 | 0.517 |
| Qwen/SAE-Res-Qwen3-1.7B-Base-W32K-L0_50 | 21 (75%) | 50.0 | 0.2784 | 0.2675 | 0.750 |
| Qwen/SAE-Res-Qwen3-1.7B-Base-W32K-L0_100 | 7 (25%) | 100.0 | 1.3988 | 1.3783 | 0.453 |
| Qwen/SAE-Res-Qwen3-1.7B-Base-W32K-L0_100 | 14 (50%) | 100.0 | 0.9668 | 0.9533 | 0.534 |
| Qwen/SAE-Res-Qwen3-1.7B-Base-W32K-L0_100 | 21 (75%) | 100.0 | 0.1787 | 0.1696 | 0.800 |

#### Task behaviour at equal count (step 5)

Every MLP replaced at once. Mask arms keep K neurons a token on average over tokens; top-k keeps the same count at every token. Mean over the seeds with kept weights (42, 0, 1 at 64 and 128 a layer; 0 and 1 at 32 and 256). Agreement: the share of rows where the arm picks the unmodified model's answer. Logit difference kept: the mean logit difference with every MLP replaced over the unmodified model's (1 is the model's behaviour). Readings pair the seeds: ahead or behind only if so in every seed (the number of seeds in brackets).

Unmodified Qwen3-0.6B: arc_easy 0.609, hellaswag 0.478, mmlu 0.400; IOI logit difference 6.02, MCQA 3.55; second text loss 3.503 nats.

##### Qwen3-0.6B

| Measure | Neurons a layer | Top-k + correction | Cut-off + correction | The method | Method against top-k | Method against cut-off |
|---|---|---|---|---|---|---|
| KL (test rows) | 32 | 0.5476 | 0.5143 | 0.4563 | ahead (2) | ahead (2) |
| KL (test rows) | 64 | 0.4310 | 0.4012 | 0.3632 | ahead (3) | ahead (3) |
| KL (test rows) | 128 | 0.3317 | 0.3060 | 0.2856 | ahead (3) | ahead (3) |
| KL (test rows) | 256 | 0.2526 | 0.2340 | 0.2259 | ahead (2) | ahead (2) |
| Loss increase | 32 | 0.3462 | 0.3141 | 0.2544 | ahead (2) | ahead (2) |
| Loss increase | 64 | 0.2371 | 0.2073 | 0.1684 | ahead (3) | ahead (3) |
| Loss increase | 128 | 0.1446 | 0.1300 | 0.1000 | ahead (3) | ahead (3) |
| Loss increase | 256 | 0.0771 | 0.0603 | 0.0524 | ahead (2) | ahead (2) |
| Top-1 agreement | 32 | 0.6297 | 0.6370 | 0.6563 | ahead (2) | ahead (2) |
| Top-1 agreement | 64 | 0.6668 | 0.6727 | 0.6885 | ahead (3) | ahead (3) |
| Top-1 agreement | 128 | 0.7042 | 0.7080 | 0.7200 | ahead (3) | ahead (3) |
| Top-1 agreement | 256 | 0.7378 | 0.7442 | 0.7489 | ahead (2) | ahead (2) |
| KL, second text | 32 | 0.6648 | 0.6229 | 0.5546 | ahead (2) | ahead (2) |
| KL, second text | 64 | 0.5191 | 0.4834 | 0.4434 | ahead (3) | ahead (3) |
| KL, second text | 128 | 0.4043 | 0.3589 | 0.3468 | ahead (3) | ahead (3) |
| KL, second text | 256 | 0.3116 | 0.2878 | 0.2792 | ahead (2) | ahead (2) |
| Loss increase, second text | 32 | 0.4863 | 0.4427 | 0.3659 | ahead (2) | ahead (2) |
| Loss increase, second text | 64 | 0.3351 | 0.2969 | 0.2531 | ahead (3) | ahead (3) |
| Loss increase, second text | 128 | 0.2193 | 0.1816 | 0.1603 | ahead (3) | ahead (3) |
| Loss increase, second text | 256 | 0.1321 | 0.1195 | 0.1073 | ahead (2) | ahead (2) |
| Top-1 agreement, second text | 32 | 0.6038 | 0.6097 | 0.6319 | ahead (2) | ahead (2) |
| Top-1 agreement, second text | 64 | 0.6502 | 0.6543 | 0.6679 | ahead (3) | ahead (3) |
| Top-1 agreement, second text | 128 | 0.6891 | 0.6992 | 0.7046 | ahead (3) | level (3) |
| Top-1 agreement, second text | 256 | 0.7232 | 0.7292 | 0.7323 | ahead (2) | ahead (2) |
| ARC-Easy accuracy | 32 | 0.4819 | 0.4920 | 0.4945 | ahead (2) | level (2) |
| ARC-Easy accuracy | 64 | 0.5094 | 0.5316 | 0.5283 | ahead (3) | level (3) |
| ARC-Easy accuracy | 128 | 0.5375 | 0.5592 | 0.5643 | ahead (3) | ahead (3) |
| ARC-Easy accuracy | 256 | 0.5774 | 0.5551 | 0.5636 | level (2) | level (2) |
| ARC-Easy agreement | 32 | 0.6458 | 0.6570 | 0.6675 | ahead (2) | ahead (2) |
| ARC-Easy agreement | 64 | 0.6843 | 0.7024 | 0.7047 | ahead (3) | level (3) |
| ARC-Easy agreement | 128 | 0.7219 | 0.7414 | 0.7490 | ahead (3) | ahead (3) |
| ARC-Easy agreement | 256 | 0.7643 | 0.7544 | 0.7660 | level (2) | level (2) |
| HellaSwag accuracy | 32 | 0.3375 | 0.3585 | 0.3605 | ahead (2) | ahead (2) |
| HellaSwag accuracy | 64 | 0.3710 | 0.3727 | 0.3790 | level (3) | ahead (3) |
| HellaSwag accuracy | 128 | 0.4000 | 0.4110 | 0.4093 | ahead (3) | level (3) |
| HellaSwag accuracy | 256 | 0.4240 | 0.4235 | 0.4255 | level (2) | ahead (2) |
| HellaSwag agreement | 32 | 0.7170 | 0.7310 | 0.7315 | ahead (2) | level (2) |
| HellaSwag agreement | 64 | 0.7630 | 0.7650 | 0.7790 | ahead (3) | ahead (3) |
| HellaSwag agreement | 128 | 0.8037 | 0.8077 | 0.8153 | level (3) | ahead (3) |
| HellaSwag agreement | 256 | 0.8295 | 0.8385 | 0.8465 | ahead (2) | ahead (2) |
| MMLU accuracy | 32 | 0.2675 | 0.2765 | 0.2865 | level (2) | ahead (2) |
| MMLU accuracy | 64 | 0.3013 | 0.2873 | 0.3030 | level (3) | ahead (3) |
| MMLU accuracy | 128 | 0.2950 | 0.3707 | 0.3407 | level (3) | behind (3) |
| MMLU accuracy | 256 | 0.3440 | 0.3380 | 0.3410 | level (2) | level (2) |
| MMLU agreement | 32 | 0.4455 | 0.4100 | 0.4090 | behind (2) | level (2) |
| MMLU agreement | 64 | 0.4097 | 0.4213 | 0.4450 | level (3) | level (3) |
| MMLU agreement | 128 | 0.5213 | 0.3687 | 0.4667 | level (3) | ahead (3) |
| MMLU agreement | 256 | 0.5400 | 0.5490 | 0.5530 | level (2) | ahead (2) |
| IOI logit difference kept | 32 | 0.9197 | 0.8651 | 0.8965 | behind (2) | level (2) |
| IOI logit difference kept | 64 | 0.8960 | 0.8975 | 0.8881 | level (3) | level (3) |
| IOI logit difference kept | 128 | 0.9505 | 0.9440 | 0.9517 | level (3) | level (3) |
| IOI logit difference kept | 256 | 0.9624 | 0.9745 | 0.9624 | level (2) | level (2) |
| MCQA logit difference kept | 32 | 0.0927 | 0.6939 | 0.1807 | ahead (2) | behind (2) |
| MCQA logit difference kept | 64 | 0.7595 | 0.5400 | 0.3354 | behind (3) | level (3) |
| MCQA logit difference kept | 128 | 0.6003 | 0.7397 | 0.6191 | level (3) | level (3) |
| MCQA logit difference kept | 256 | 0.9017 | 0.8627 | 0.9163 | behind (2) | level (2) |
| KL p50 | 32 | 0.3520 | 0.3445 | 0.3003 | ahead (2) | ahead (2) |
| KL p50 | 64 | 0.2717 | 0.2666 | 0.2351 | ahead (3) | ahead (3) |
| KL p50 | 128 | 0.2038 | 0.2033 | 0.1805 | ahead (3) | ahead (3) |
| KL p50 | 256 | 0.1513 | 0.1449 | 0.1388 | ahead (2) | ahead (2) |
| KL p90 | 32 | 1.1690 | 1.0886 | 0.9689 | ahead (2) | ahead (2) |
| KL p90 | 64 | 0.9117 | 0.8421 | 0.7698 | ahead (3) | ahead (3) |
| KL p90 | 128 | 0.7011 | 0.6411 | 0.6038 | ahead (3) | ahead (3) |
| KL p90 | 256 | 0.5335 | 0.4931 | 0.4776 | ahead (2) | ahead (2) |
| KL p99 | 32 | 3.5368 | 3.1102 | 2.8070 | ahead (2) | ahead (2) |
| KL p99 | 64 | 2.9199 | 2.4819 | 2.3000 | ahead (3) | ahead (3) |
| KL p99 | 128 | 2.3285 | 1.8914 | 1.8904 | ahead (3) | level (3) |
| KL p99 | 256 | 1.8244 | 1.6046 | 1.5613 | ahead (2) | ahead (2) |

Unmodified Qwen3-1.7B: arc_easy 0.723, hellaswag 0.613, mmlu 0.547; IOI logit difference 9.56, MCQA 2.69; second text loss 3.190 nats.

##### Qwen3-1.7B

| Measure | Neurons a layer | Top-k + correction | Cut-off + correction | The method | Method against top-k | Method against cut-off |
|---|---|---|---|---|---|---|
| KL (test rows) | 32 | 0.7240 | 0.6810 | 0.6345 | ahead (2) | ahead (2) |
| KL (test rows) | 64 | 0.5632 | 0.5331 | 0.4707 | ahead (3) | ahead (3) |
| KL (test rows) | 128 | 0.4093 | 0.3727 | 0.3537 | ahead (3) | ahead (3) |
| KL (test rows) | 256 | 0.2955 | 0.2667 | 0.2603 | ahead (2) | ahead (2) |
| Loss increase | 32 | 0.4457 | 0.4117 | 0.3675 | ahead (2) | ahead (2) |
| Loss increase | 64 | 0.2970 | 0.2738 | 0.2161 | ahead (3) | ahead (3) |
| Loss increase | 128 | 0.1691 | 0.1362 | 0.1158 | ahead (3) | ahead (3) |
| Loss increase | 256 | 0.0756 | 0.0518 | 0.0463 | ahead (2) | ahead (2) |
| Top-1 agreement | 32 | 0.6163 | 0.6252 | 0.6329 | ahead (2) | ahead (2) |
| Top-1 agreement | 64 | 0.6572 | 0.6629 | 0.6789 | ahead (3) | ahead (3) |
| Top-1 agreement | 128 | 0.7017 | 0.7102 | 0.7182 | ahead (3) | ahead (3) |
| Top-1 agreement | 256 | 0.7439 | 0.7520 | 0.7557 | ahead (2) | ahead (2) |
| KL, second text | 32 | 0.9950 | 0.9418 | 0.8670 | ahead (2) | ahead (2) |
| KL, second text | 64 | 0.7826 | 0.7467 | 0.6376 | ahead (3) | ahead (3) |
| KL, second text | 128 | 0.5619 | 0.5139 | 0.4830 | ahead (3) | ahead (3) |
| KL, second text | 256 | 0.4167 | 0.3766 | 0.3693 | ahead (2) | ahead (2) |
| Loss increase, second text | 32 | 0.5965 | 0.5571 | 0.4766 | ahead (2) | ahead (2) |
| Loss increase, second text | 64 | 0.3959 | 0.3712 | 0.2567 | ahead (3) | ahead (3) |
| Loss increase, second text | 128 | 0.1938 | 0.1552 | 0.1235 | ahead (3) | ahead (3) |
| Loss increase, second text | 256 | 0.0729 | 0.0419 | 0.0387 | ahead (2) | ahead (2) |
| Top-1 agreement, second text | 32 | 0.5862 | 0.5943 | 0.5996 | ahead (2) | level (2) |
| Top-1 agreement, second text | 64 | 0.6297 | 0.6340 | 0.6570 | ahead (3) | ahead (3) |
| Top-1 agreement, second text | 128 | 0.6837 | 0.6916 | 0.7013 | ahead (3) | ahead (3) |
| Top-1 agreement, second text | 256 | 0.7264 | 0.7354 | 0.7375 | ahead (2) | ahead (2) |
| ARC-Easy accuracy | 32 | 0.5509 | 0.5920 | 0.5926 | ahead (2) | level (2) |
| ARC-Easy accuracy | 64 | 0.6195 | 0.6306 | 0.6423 | ahead (3) | ahead (3) |
| ARC-Easy accuracy | 128 | 0.6730 | 0.6813 | 0.6822 | level (3) | level (3) |
| ARC-Easy accuracy | 256 | 0.7008 | 0.7163 | 0.7085 | ahead (2) | behind (2) |
| ARC-Easy agreement | 32 | 0.6404 | 0.6719 | 0.6846 | ahead (2) | ahead (2) |
| ARC-Easy agreement | 64 | 0.7113 | 0.7205 | 0.7409 | ahead (3) | ahead (3) |
| ARC-Easy agreement | 128 | 0.7646 | 0.7789 | 0.7813 | ahead (3) | level (3) |
| ARC-Easy agreement | 256 | 0.7978 | 0.8087 | 0.8108 | ahead (2) | level (2) |
| HellaSwag accuracy | 32 | 0.4230 | 0.4255 | 0.4455 | ahead (2) | ahead (2) |
| HellaSwag accuracy | 64 | 0.4603 | 0.4703 | 0.4883 | ahead (3) | ahead (3) |
| HellaSwag accuracy | 128 | 0.5107 | 0.5273 | 0.5243 | ahead (3) | level (3) |
| HellaSwag accuracy | 256 | 0.5575 | 0.5570 | 0.5615 | ahead (2) | level (2) |
| HellaSwag agreement | 32 | 0.6995 | 0.7070 | 0.7230 | ahead (2) | ahead (2) |
| HellaSwag agreement | 64 | 0.7433 | 0.7640 | 0.7707 | ahead (3) | level (3) |
| HellaSwag agreement | 128 | 0.8007 | 0.8103 | 0.8110 | ahead (3) | level (3) |
| HellaSwag agreement | 256 | 0.8470 | 0.8540 | 0.8545 | level (2) | level (2) |
| MMLU accuracy | 32 | 0.3080 | 0.3085 | 0.3180 | ahead (2) | level (2) |
| MMLU accuracy | 64 | 0.3517 | 0.3553 | 0.3540 | level (3) | level (3) |
| MMLU accuracy | 128 | 0.4053 | 0.4257 | 0.4003 | behind (3) | behind (3) |
| MMLU accuracy | 256 | 0.4405 | 0.4660 | 0.4540 | ahead (2) | behind (2) |
| MMLU agreement | 32 | 0.3215 | 0.3220 | 0.3440 | ahead (2) | ahead (2) |
| MMLU agreement | 64 | 0.3870 | 0.3887 | 0.4003 | level (3) | level (3) |
| MMLU agreement | 128 | 0.4597 | 0.4807 | 0.4580 | level (3) | behind (3) |
| MMLU agreement | 256 | 0.5260 | 0.5590 | 0.5415 | ahead (2) | behind (2) |
| IOI logit difference kept | 32 | 0.6673 | 0.6915 | 0.6888 | ahead (2) | level (2) |
| IOI logit difference kept | 64 | 0.7740 | 0.7189 | 0.7479 | behind (3) | level (3) |
| IOI logit difference kept | 128 | 0.8317 | 0.8185 | 0.8127 | level (3) | behind (3) |
| IOI logit difference kept | 256 | 0.8848 | 0.9055 | 0.8995 | ahead (2) | behind (2) |
| MCQA logit difference kept | 32 | 0.8651 | 0.9979 | 0.7018 | behind (2) | level (2) |
| MCQA logit difference kept | 64 | 1.0665 | 1.0390 | 0.5378 | behind (3) | behind (3) |
| MCQA logit difference kept | 128 | 1.0862 | 0.7075 | 0.5105 | behind (3) | level (3) |
| MCQA logit difference kept | 256 | 0.4917 | 0.6429 | 0.3108 | level (2) | behind (2) |
| KL p50 | 32 | 0.4162 | 0.4030 | 0.3839 | ahead (2) | ahead (2) |
| KL p50 | 64 | 0.3129 | 0.3061 | 0.2762 | ahead (3) | ahead (3) |
| KL p50 | 128 | 0.2235 | 0.2156 | 0.1990 | ahead (3) | ahead (3) |
| KL p50 | 256 | 0.1545 | 0.1463 | 0.1410 | ahead (2) | ahead (2) |
| KL p90 | 32 | 1.6740 | 1.5572 | 1.4412 | ahead (2) | ahead (2) |
| KL p90 | 64 | 1.2811 | 1.2071 | 1.0651 | ahead (3) | ahead (3) |
| KL p90 | 128 | 0.9195 | 0.8353 | 0.7974 | ahead (3) | ahead (3) |
| KL p90 | 256 | 0.6608 | 0.5986 | 0.5856 | ahead (2) | ahead (2) |
| KL p99 | 32 | 4.9430 | 4.5331 | 4.1266 | ahead (2) | ahead (2) |
| KL p99 | 64 | 4.1810 | 3.8078 | 3.2306 | ahead (3) | ahead (3) |
| KL p99 | 128 | 3.1672 | 2.6557 | 2.5794 | ahead (3) | ahead (3) |
| KL p99 | 256 | 2.4001 | 2.0192 | 2.0003 | ahead (2) | ahead (2) |

#### Task behaviour at equal KL (step 5)

Each arm at the count where its test KL reaches the target (tuned top-k's three-seed test mean at 64 or 128 a layer), every measure interpolated linearly in the logarithm of the count between the two counts either side, seed by seed. Mask arms keep K neurons a token on average over tokens. A seed enters a cell only when it has kept weights at both counts either side (seed 42 only between 64 and 128). Readings pair the seeds.

##### Qwen3-0.6B

| Measure | Target | Top-k + correction | Cut-off + correction | The method | Method against top-k | Method against cut-off |
|---|---|---|---|---|---|---|
| Loss increase | 0.4310 (64 a layer) | 0.2372 | 0.2354 | 0.2310 | ahead (2) | ahead (2) |
| Loss increase | 0.3317 (128 a layer) | 0.1447 | 0.1509 | 0.1406 | ahead (3) | ahead (3) |
| Top-1 agreement | 0.4310 (64 a layer) | 0.6670 | 0.6633 | 0.6650 | behind (2) | ahead (2) |
| Top-1 agreement | 0.3317 (128 a layer) | 0.7042 | 0.6985 | 0.7013 | behind (3) | ahead (3) |
| KL, second text | 0.4310 (64 a layer) | 0.5194 | 0.5224 | 0.5244 | behind (2) | level (2) |
| KL, second text | 0.3317 (128 a layer) | 0.4042 | 0.3924 | 0.4040 | level (3) | behind (3) |
| Loss increase, second text | 0.4310 (64 a layer) | 0.3375 | 0.3411 | 0.3353 | level (2) | level (2) |
| Loss increase, second text | 0.3317 (128 a layer) | 0.2191 | 0.2125 | 0.2154 | level (3) | level (3) |
| Top-1 agreement, second text | 0.4310 (64 a layer) | 0.6493 | 0.6412 | 0.6417 | behind (2) | level (2) |
| Top-1 agreement, second text | 0.3317 (128 a layer) | 0.6892 | 0.6872 | 0.6828 | behind (3) | behind (3) |
| ARC-Easy accuracy | 0.4310 (64 a layer) | 0.5098 | 0.5163 | 0.5045 | behind (2) | behind (2) |
| ARC-Easy accuracy | 0.3317 (128 a layer) | 0.5377 | 0.5519 | 0.5428 | ahead (3) | behind (3) |
| ARC-Easy agreement | 0.4310 (64 a layer) | 0.6867 | 0.6866 | 0.6784 | behind (2) | behind (2) |
| ARC-Easy agreement | 0.3317 (128 a layer) | 0.7222 | 0.7310 | 0.7227 | level (3) | behind (3) |
| HellaSwag accuracy | 0.4310 (64 a layer) | 0.3720 | 0.3714 | 0.3667 | behind (2) | behind (2) |
| HellaSwag accuracy | 0.3317 (128 a layer) | 0.3999 | 0.4005 | 0.3914 | behind (3) | level (3) |
| HellaSwag agreement | 0.4310 (64 a layer) | 0.7611 | 0.7556 | 0.7439 | behind (2) | behind (2) |
| HellaSwag agreement | 0.3317 (128 a layer) | 0.8036 | 0.7961 | 0.7932 | behind (3) | level (3) |
| MMLU accuracy | 0.4310 (64 a layer) | 0.3076 | 0.2730 | 0.2889 | behind (2) | ahead (2) |
| MMLU accuracy | 0.3317 (128 a layer) | 0.2962 | 0.3485 | 0.3198 | ahead (3) | behind (3) |
| MMLU agreement | 0.4310 (64 a layer) | 0.4373 | 0.4329 | 0.4143 | behind (2) | behind (2) |
| MMLU agreement | 0.3317 (128 a layer) | 0.5202 | 0.3825 | 0.4529 | level (3) | ahead (3) |
| IOI logit difference kept | 0.4310 (64 a layer) | 0.9030 | 0.8923 | 0.8879 | behind (2) | level (2) |
| IOI logit difference kept | 0.3317 (128 a layer) | 0.9497 | 0.9314 | 0.9148 | behind (3) | level (3) |
| MCQA logit difference kept | 0.4310 (64 a layer) | 0.6878 | 0.4971 | 0.2504 | behind (2) | level (2) |
| MCQA logit difference kept | 0.3317 (128 a layer) | 0.6089 | 0.6907 | 0.4530 | level (3) | level (3) |
| KL p50 | 0.4310 (64 a layer) | 0.2718 | 0.2871 | 0.2825 | behind (2) | ahead (2) |
| KL p50 | 0.3317 (128 a layer) | 0.2038 | 0.2203 | 0.2129 | behind (3) | ahead (3) |
| KL p90 | 0.4310 (64 a layer) | 0.9118 | 0.9073 | 0.9147 | behind (2) | behind (2) |
| KL p90 | 0.3317 (128 a layer) | 0.7011 | 0.6953 | 0.7022 | behind (3) | behind (3) |
| KL p99 | 0.4310 (64 a layer) | 2.9196 | 2.6487 | 2.6722 | ahead (2) | behind (2) |
| KL p99 | 0.3317 (128 a layer) | 2.3280 | 2.0504 | 2.1332 | ahead (3) | behind (3) |

##### Qwen3-1.7B

| Measure | Target | Top-k + correction | Cut-off + correction | The method | Method against top-k | Method against cut-off |
|---|---|---|---|---|---|---|
| Loss increase | 0.5632 (64 a layer) | 0.2978 | 0.3026 | 0.3026 | behind (2) | level (2) |
| Loss increase | 0.4093 (128 a layer) | 0.1690 | 0.1676 | 0.1634 | ahead (3) | ahead (3) |
| Top-1 agreement | 0.5632 (64 a layer) | 0.6576 | 0.6552 | 0.6531 | behind (2) | behind (2) |
| Top-1 agreement | 0.4093 (128 a layer) | 0.7019 | 0.6994 | 0.6995 | behind (3) | level (3) |
| KL, second text | 0.5632 (64 a layer) | 0.7873 | 0.7911 | 0.7668 | ahead (2) | ahead (2) |
| KL, second text | 0.4093 (128 a layer) | 0.5624 | 0.5668 | 0.5566 | ahead (3) | ahead (3) |
| Loss increase, second text | 0.5632 (64 a layer) | 0.3975 | 0.4134 | 0.3802 | ahead (2) | ahead (2) |
| Loss increase, second text | 0.4093 (128 a layer) | 0.1947 | 0.2041 | 0.1869 | ahead (3) | ahead (3) |
| Top-1 agreement, second text | 0.5632 (64 a layer) | 0.6286 | 0.6254 | 0.6247 | behind (2) | level (2) |
| Top-1 agreement, second text | 0.4093 (128 a layer) | 0.6837 | 0.6785 | 0.6802 | behind (3) | ahead (3) |
| ARC-Easy accuracy | 0.5632 (64 a layer) | 0.6191 | 0.6223 | 0.6141 | behind (2) | behind (2) |
| ARC-Easy accuracy | 0.4093 (128 a layer) | 0.6728 | 0.6698 | 0.6635 | behind (3) | behind (3) |
| ARC-Easy agreement | 0.5632 (64 a layer) | 0.7143 | 0.7116 | 0.7086 | behind (2) | level (2) |
| ARC-Easy agreement | 0.4093 (128 a layer) | 0.7645 | 0.7657 | 0.7624 | level (3) | level (3) |
| HellaSwag accuracy | 0.5632 (64 a layer) | 0.4593 | 0.4645 | 0.4635 | ahead (2) | level (2) |
| HellaSwag accuracy | 0.4093 (128 a layer) | 0.5108 | 0.5143 | 0.5071 | level (3) | level (3) |
| HellaSwag agreement | 0.5632 (64 a layer) | 0.7440 | 0.7579 | 0.7442 | level (2) | behind (2) |
| HellaSwag agreement | 0.4093 (128 a layer) | 0.8008 | 0.7995 | 0.7918 | behind (3) | behind (3) |
| MMLU accuracy | 0.5632 (64 a layer) | 0.3512 | 0.3342 | 0.3346 | behind (2) | level (2) |
| MMLU accuracy | 0.4093 (128 a layer) | 0.4057 | 0.4103 | 0.3781 | behind (3) | behind (3) |
| MMLU agreement | 0.5632 (64 a layer) | 0.3886 | 0.3658 | 0.3703 | behind (2) | ahead (2) |
| MMLU agreement | 0.4093 (128 a layer) | 0.4603 | 0.4603 | 0.4303 | behind (3) | behind (3) |
| IOI logit difference kept | 0.5632 (64 a layer) | 0.7864 | 0.7106 | 0.7210 | behind (2) | level (2) |
| IOI logit difference kept | 0.4093 (128 a layer) | 0.8327 | 0.7966 | 0.7829 | behind (3) | behind (3) |
| MCQA logit difference kept | 0.5632 (64 a layer) | 1.1085 | 1.0325 | 0.5749 | behind (2) | behind (2) |
| MCQA logit difference kept | 0.4093 (128 a layer) | 1.0713 | 0.7791 | 0.5252 | behind (3) | behind (3) |
| KL p50 | 0.5632 (64 a layer) | 0.3120 | 0.3242 | 0.3367 | behind (2) | behind (2) |
| KL p50 | 0.4093 (128 a layer) | 0.2234 | 0.2363 | 0.2357 | behind (3) | level (3) |
| KL p90 | 0.5632 (64 a layer) | 1.2798 | 1.2790 | 1.2772 | level (2) | level (2) |
| KL p90 | 0.4093 (128 a layer) | 0.9198 | 0.9200 | 0.9246 | behind (3) | behind (3) |
| KL p99 | 0.5632 (64 a layer) | 4.2032 | 3.9823 | 3.7393 | ahead (2) | ahead (2) |
| KL p99 | 0.4093 (128 a layer) | 3.1660 | 2.9178 | 2.8890 | ahead (3) | ahead (3) |

#### Per-token KL and agreement by the count a token received (step 5)

Test rows, every scored token. The count is the token's number of kept neurons summed over the 28 layers; tokens are ranked by it and cut into ten equal groups (ties broken at random). Top-k gives every token the same count and has one group. Mean over the seeds with kept weights.

| Model | Neurons a layer | Arm | Decile of the count | Count a token (mean) | KL p50 | KL p90 | KL p99 | Top-1 agreement |
|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B | 64 | Top-k + trained correction (tuned; same count at every token) | all | 1792 | 0.2717 | 0.9117 | 2.9199 | 0.667 |
| Qwen3-0.6B | 64 | Tracked cut-off + trained correction | all | 1791 | 0.2666 | 0.8421 | 2.4819 | 0.673 |
| | | | 1 | 1110 | 0.2380 | 0.6665 | 1.6067 | 0.639 |
| | | | 2 | 1377 | 0.2463 | 0.6719 | 1.6765 | 0.663 |
| | | | 3 | 1530 | 0.2557 | 0.7068 | 1.8057 | 0.672 |
| | | | 4 | 1649 | 0.2578 | 0.7338 | 1.8535 | 0.683 |
| | | | 5 | 1750 | 0.2610 | 0.7621 | 1.9663 | 0.683 |
| | | | 6 | 1843 | 0.2661 | 0.8135 | 2.1647 | 0.684 |
| | | | 7 | 1937 | 0.2728 | 0.8588 | 2.3591 | 0.681 |
| | | | 8 | 2043 | 0.2822 | 0.9261 | 2.5913 | 0.680 |
| | | | 9 | 2182 | 0.2925 | 1.0304 | 3.0138 | 0.675 |
| | | | 10 | 2490 | 0.3328 | 1.4156 | 4.1928 | 0.667 |
| Qwen3-0.6B | 64 | The method | all | 1792 | 0.2351 | 0.7698 | 2.3000 | 0.689 |
| | | | 1 | 1150 | 0.1834 | 0.5770 | 1.5590 | 0.684 |
| | | | 2 | 1388 | 0.1947 | 0.5985 | 1.6058 | 0.702 |
| | | | 3 | 1526 | 0.2069 | 0.6188 | 1.6215 | 0.704 |
| | | | 4 | 1634 | 0.2140 | 0.6337 | 1.6382 | 0.705 |
| | | | 5 | 1727 | 0.2226 | 0.6550 | 1.7407 | 0.706 |
| | | | 6 | 1817 | 0.2345 | 0.6898 | 1.8186 | 0.700 |
| | | | 7 | 1911 | 0.2470 | 0.7336 | 2.0289 | 0.690 |
| | | | 8 | 2021 | 0.2669 | 0.8094 | 2.2560 | 0.679 |
| | | | 9 | 2177 | 0.2990 | 0.9506 | 2.6929 | 0.664 |
| | | | 10 | 2571 | 0.3830 | 1.4884 | 4.0357 | 0.652 |
| Qwen3-0.6B | 128 | Top-k + trained correction (tuned; same count at every token) | all | 3584 | 0.2038 | 0.7011 | 2.3285 | 0.704 |
| Qwen3-0.6B | 128 | Tracked cut-off + trained correction | all | 3581 | 0.2033 | 0.6411 | 1.8914 | 0.708 |
| | | | 1 | 2283 | 0.1734 | 0.4688 | 1.1515 | 0.687 |
| | | | 2 | 2801 | 0.1936 | 0.5307 | 1.3388 | 0.697 |
| | | | 3 | 3092 | 0.1959 | 0.5459 | 1.3741 | 0.710 |
| | | | 4 | 3312 | 0.1966 | 0.5678 | 1.4525 | 0.716 |
| | | | 5 | 3498 | 0.2010 | 0.5871 | 1.5298 | 0.715 |
| | | | 6 | 3672 | 0.2037 | 0.6121 | 1.6539 | 0.717 |
| | | | 7 | 3849 | 0.2102 | 0.6489 | 1.7724 | 0.715 |
| | | | 8 | 4051 | 0.2186 | 0.7090 | 1.9142 | 0.709 |
| | | | 9 | 4320 | 0.2226 | 0.7770 | 2.2133 | 0.710 |
| | | | 10 | 4927 | 0.2494 | 1.0846 | 3.3741 | 0.705 |
| Qwen3-0.6B | 128 | The method | all | 3586 | 0.1805 | 0.6038 | 1.8904 | 0.720 |
| | | | 1 | 2417 | 0.1434 | 0.4515 | 1.2359 | 0.712 |
| | | | 2 | 2881 | 0.1579 | 0.4816 | 1.3621 | 0.721 |
| | | | 3 | 3150 | 0.1657 | 0.4936 | 1.3399 | 0.726 |
| | | | 4 | 3353 | 0.1659 | 0.5033 | 1.3571 | 0.736 |
| | | | 5 | 3524 | 0.1704 | 0.5166 | 1.3943 | 0.737 |
| | | | 6 | 3680 | 0.1784 | 0.5462 | 1.5289 | 0.732 |
| | | | 7 | 3837 | 0.1875 | 0.5839 | 1.6277 | 0.723 |
| | | | 8 | 4013 | 0.2014 | 0.6450 | 1.8629 | 0.715 |
| | | | 9 | 4244 | 0.2224 | 0.7463 | 2.1784 | 0.706 |
| | | | 10 | 4764 | 0.2708 | 1.1600 | 3.5302 | 0.692 |
| Qwen3-1.7B | 64 | Top-k + trained correction (tuned; same count at every token) | all | 1792 | 0.3129 | 1.2811 | 4.1810 | 0.657 |
| Qwen3-1.7B | 64 | Tracked cut-off + trained correction | all | 1794 | 0.3061 | 1.2071 | 3.8078 | 0.663 |
| | | | 1 | 1176 | 0.2250 | 0.8059 | 2.4370 | 0.665 |
| | | | 2 | 1413 | 0.2719 | 0.9492 | 2.7960 | 0.665 |
| | | | 3 | 1556 | 0.3003 | 1.0256 | 2.9905 | 0.666 |
| | | | 4 | 1666 | 0.3032 | 1.0511 | 3.0401 | 0.671 |
| | | | 5 | 1759 | 0.3030 | 1.0697 | 3.1213 | 0.674 |
| | | | 6 | 1845 | 0.3075 | 1.1221 | 3.2763 | 0.673 |
| | | | 7 | 1930 | 0.3171 | 1.2053 | 3.5385 | 0.669 |
| | | | 8 | 2025 | 0.3316 | 1.3130 | 3.8997 | 0.664 |
| | | | 9 | 2149 | 0.3659 | 1.5380 | 4.5476 | 0.648 |
| | | | 10 | 2420 | 0.4234 | 2.1576 | 5.7991 | 0.634 |
| Qwen3-1.7B | 64 | The method | all | 1793 | 0.2762 | 1.0651 | 3.2306 | 0.679 |
| | | | 1 | 1105 | 0.2062 | 0.6693 | 1.9188 | 0.685 |
| | | | 2 | 1343 | 0.2381 | 0.8071 | 2.2720 | 0.691 |
| | | | 3 | 1482 | 0.2571 | 0.8667 | 2.4888 | 0.691 |
| | | | 4 | 1594 | 0.2641 | 0.9097 | 2.5576 | 0.688 |
| | | | 5 | 1696 | 0.2732 | 0.9361 | 2.6614 | 0.687 |
| | | | 6 | 1797 | 0.2855 | 0.9901 | 2.7473 | 0.682 |
| | | | 7 | 1906 | 0.2990 | 1.0540 | 2.9298 | 0.677 |
| | | | 8 | 2038 | 0.3181 | 1.1429 | 3.2325 | 0.670 |
| | | | 9 | 2231 | 0.3487 | 1.3405 | 3.7470 | 0.659 |
| | | | 10 | 2740 | 0.3930 | 2.0161 | 5.1435 | 0.659 |
| Qwen3-1.7B | 128 | Top-k + trained correction (tuned; same count at every token) | all | 3584 | 0.2235 | 0.9195 | 3.1672 | 0.702 |
| Qwen3-1.7B | 128 | Tracked cut-off + trained correction | all | 3586 | 0.2156 | 0.8353 | 2.6557 | 0.710 |
| | | | 1 | 2310 | 0.1692 | 0.5392 | 1.5988 | 0.705 |
| | | | 2 | 2772 | 0.2062 | 0.6707 | 1.9495 | 0.703 |
| | | | 3 | 3054 | 0.2201 | 0.7311 | 2.1087 | 0.705 |
| | | | 4 | 3278 | 0.2200 | 0.7517 | 2.1242 | 0.713 |
| | | | 5 | 3473 | 0.2175 | 0.7574 | 2.1746 | 0.715 |
| | | | 6 | 3655 | 0.2171 | 0.7908 | 2.3014 | 0.720 |
| | | | 7 | 3844 | 0.2191 | 0.8345 | 2.4173 | 0.717 |
| | | | 8 | 4062 | 0.2264 | 0.9125 | 2.6990 | 0.715 |
| | | | 9 | 4361 | 0.2408 | 1.0535 | 3.1212 | 0.708 |
| | | | 10 | 5045 | 0.2646 | 1.4796 | 4.4289 | 0.701 |
| Qwen3-1.7B | 128 | The method | all | 3588 | 0.1990 | 0.7974 | 2.5794 | 0.718 |
| | | | 1 | 2376 | 0.1440 | 0.4970 | 1.5619 | 0.725 |
| | | | 2 | 2817 | 0.1745 | 0.6123 | 1.8662 | 0.726 |
| | | | 3 | 3074 | 0.1888 | 0.6656 | 1.9804 | 0.724 |
| | | | 4 | 3275 | 0.1953 | 0.6861 | 2.0159 | 0.723 |
| | | | 5 | 3453 | 0.1985 | 0.7025 | 2.0393 | 0.726 |
| | | | 6 | 3625 | 0.2043 | 0.7337 | 2.1304 | 0.724 |
| | | | 7 | 3808 | 0.2138 | 0.7853 | 2.2907 | 0.718 |
| | | | 8 | 4025 | 0.2238 | 0.8563 | 2.5534 | 0.713 |
| | | | 9 | 4333 | 0.2421 | 1.0007 | 3.0128 | 0.705 |
| | | | 10 | 5098 | 0.2825 | 1.5484 | 4.4204 | 0.698 |

#### Sparse probing of the method with the correction at 1e-4 (Qwen3-1.7B, 64 a layer)

Same settings as the earlier probing (113 datasets, all MLP neurons at the last token, k units by class-mean gap, L1 logistic regression, test AUC). Mask arms keep K neurons a token on average. The method at 1e-4 is the brief's frozen rate; the reported Qwen3-1.7B arm used 3e-5, chosen on validation KL.

| Arm | Seed | Test KL | k = 1 | k = 5 | k = 16 |
|---|---|---|---|---|---|
| The method, correction at 1e-4 | 42 | 0.4918 | 0.6716 | 0.7506 | 0.8102 |
| The method, correction at 1e-4 | 0 | 0.5029 | 0.6606 | 0.7473 | 0.8050 |
| The method, correction at 1e-4 | 1 | 0.5046 | 0.6626 | 0.7490 | 0.8075 |
| The method, correction at 3e-5 (as reported) | 42 | 0.4726 | 0.6515 | 0.7303 | 0.8037 |
| The method, correction at 3e-5 (as reported) | 0 | 0.4761 | 0.6489 | 0.7336 | 0.8033 |
| The method, correction at 3e-5 (as reported) | 1 | 0.4635 | 0.6465 | 0.7379 | 0.8014 |
| Top-k + correction | 42 | 0.5475 | 0.6547 | 0.7433 | 0.8074 |
| Top-k + correction | 0 | 0.5748 | 0.6578 | 0.7433 | 0.8089 |
| Top-k + correction | 1 | 0.5672 | 0.6570 | 0.7487 | 0.8065 |
| Cut-off + correction | 42 | 0.5191 | 0.6520 | 0.7403 | 0.8076 |
| Cut-off + correction | 0 | 0.5380 | 0.6502 | 0.7513 | 0.8086 |
| Cut-off + correction | 1 | 0.5423 | 0.6561 | 0.7422 | 0.8078 |

| k | 1e-4 method less top-k, by seed | Reading | 1e-4 method less the cut-off, by seed | Reading | 1e-4 method less the 3e-5 method, by seed | Reading |
|---|---|---|---|---|---|---|
| 1 | +0.0169, +0.0028, +0.0056 | ahead (3) | +0.0196, +0.0104, +0.0066 | ahead (3) | +0.0201, +0.0117, +0.0161 | ahead (3) |
| 5 | +0.0073, +0.0040, +0.0003 | ahead (3) | +0.0103, -0.0040, +0.0068 | level (3) | +0.0203, +0.0137, +0.0110 | ahead (3) |
| 16 | +0.0029, -0.0040, +0.0009 | level (3) | +0.0027, -0.0037, -0.0003 | level (3) | +0.0065, +0.0016, +0.0060 | ahead (3) |

#### The constraint turned round: minimise the count subject to KL at or under a target (step 6)

The frozen form with no count target: each kept neuron costs a price per token that a multiplier raises while the running average of the batch KL (momentum 0.95) is under the target and lowers while over (attempt 1's controller; thresholds start at the comparator's count). Target: the comparator's validation KL at that count. Scored at the gate it trains with. Pass: validation KL within 2% of the target and the count within 10% of step 2's interpolated count (the three-seed test curve at the target). The count is on average over tokens.

| Model | Target (comparator at) | Seed | Validation KL | Against the target | Neurons a layer (validation) | Step 2's count | Against it | Pass | Test KL | Neurons a layer (test) |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B | 0.4277 (64 a layer) | 42 | 0.4258 | -0.4% | 41.5 | 39.5 | +5.3% | yes | 0.4245 | 41.4 |
| Qwen3-0.6B | 0.4277 (64 a layer) | 0 | 0.4315 | +0.9% | 43.2 | 39.5 | +9.4% | yes | 0.4294 | 43.0 |
| Qwen3-0.6B | 0.4277 (64 a layer) | 1 | 0.4227 | -1.2% | 42.4 | 39.5 | +7.5% | yes | 0.4215 | 42.3 |
| Qwen3-0.6B | 0.3339 (128 a layer) | 42 | 0.3312 | -0.8% | 90.8 | 83.2 | +9.2% | yes | 0.3295 | 90.6 |
| Qwen3-0.6B | 0.3339 (128 a layer) | 0 | 0.3413 | +2.2% | 91.1 | 83.2 | +9.5% | no | 0.3409 | 90.8 |
| Qwen3-0.6B | 0.3339 (128 a layer) | 1 | 0.3257 | -2.5% | 95.6 | 83.2 | +15.0% | no | 0.3243 | 95.4 |
| Qwen3-1.7B | 0.5480 (64 a layer) | 42 | 0.5471 | -0.2% | 45.2 | 46.0 | -1.7% | yes | 0.5477 | 45.0 |
| Qwen3-1.7B | 0.5480 (64 a layer) | 0 | 0.5464 | -0.3% | 46.8 | 46.0 | +1.8% | yes | 0.5450 | 46.7 |
| Qwen3-1.7B | 0.5480 (64 a layer) | 1 | 0.5347 | -2.4% | 45.1 | 46.0 | -1.8% | no | 0.5401 | 44.9 |
| Qwen3-1.7B | 0.4049 (128 a layer) | 42 | 0.4085 | +0.9% | 89.1 | 94.5 | -5.8% | yes | 0.4084 | 88.8 |
| Qwen3-1.7B | 0.4049 (128 a layer) | 0 | 0.4135 | +2.1% | 93.5 | 94.5 | -1.1% | no | 0.4142 | 93.3 |
| Qwen3-1.7B | 0.4049 (128 a layer) | 1 | 0.3990 | -1.5% | 93.1 | 94.5 | -1.5% | yes | 0.4013 | 92.8 |

<!-- generated by scripts/fixedkl_tables.py: end -->

#### What differs from the published recipe (step 4)

Shabalin and Piotrowski, arXiv 2610.24521, appendix A.1, against our re-implementation (`trainable.loss:
fvu_plus_matched_kl`, `optim.matrix_optimizer: muon`, configs in `configs/fixedkl-pub/`):

- **Text and length.** They train on FineWeb, 10,000 steps of 32 sequences of 128 tokens with 4 accumulated (164
  million tokens); we train on our OpenWebText token file, 40,000 contexts of 256 tokens at 8 an update on
  Qwen3-0.6B and 20,000 at 4 an update on Qwen3-1.7B (10.2 and 5.1 million tokens), as the brief asks: the same text,
  contexts and contexts an update as our tuned baseline.
- **The KL's scale.** "Scaled to match the FVU loss, following Karvonen [2025]", no formula given. Ours: at every step
  the KL term is multiplied by FVU / KL of that step, both detached, so the two terms are equal in size; the loss is
  FVU + (FVU / KL) KL.
- **The FVU.** Not defined in the paper beyond "per-layer FVU". Ours: the mean over the 28 layers of each layer's FVU
  with that layer alone replaced, on the unmodified model's MLP input, against the unmodified MLP output (squared
  error over squared deviation from the batch's mean output, summed over tokens and dimensions; the first position
  left out).
- **Muon's settings.** Not given; they cite Liu et al. 2025. Ours: Nesterov momentum 0.95, five Newton-Schulz steps
  (Jordan's coefficients, bfloat16), update scaled by 0.2 sqrt(max(rows, columns)), no weight decay, one matrix a
  layer orthogonalised on its own. Adam for the biases at our usual betas (0.9, 0.999) and eps 1e-8. Muon worked from
  the first check; Adam was not needed in its place.
- **Top-k.** "Sign-split" top-k: each neuron is two features, one per sign; at most one is non-zero at a token, so this
  is top-k by |activation|, which is what we run. Per layer, dropped neurons at zero.
- **Scoring.** They discard positions 0 and 1 and score 200 batches of FineWeb; we discard position 0 and score our
  test rows (2,000 contexts), as every arm here.
- **Rank-1 term.** Their third form (recon + skip + rank1) was not run (the brief names two forms).
- **Learning rate** 1e-4, 200 warm-up steps, no decay: as published. Our tuned baseline uses 1e-4 (3e-5 on Qwen3-1.7B
  at 128 and 256 a layer), 100 warm-up steps and a cosine decay to 0.1, all chosen on validation.

#### Caveats

- **Step 4 has three seeds of the better published form at each setting**, one seed of the other form and of the
  160,000-context run. Step 3's references are deterministic evaluations (no seed).
- **Equal-KL readings rest on two or three seeds** and on interpolation between counts a factor of 2 apart. Seed 42 has
  kept weights only at 64 and 128 a layer, so cells that need 32 or 256 a layer have two seeds.
- **Benchmark differences are small against sampling error.** With 1,000 rows (2,376 for ARC-Easy) one evaluation's
  standard error is about 1.4 points of accuracy or agreement; most differences between arms at equal count or equal KL
  are 0.5 to 2 points. "Ahead in every seed" with two or three seeds is the brief's rule, not a significance test.
  MCQA's logit-difference share is noisy (210 rows, a small unmodified logit difference of 2.7 to 3.7).
- **The transcoders' all-layers KL is dominated by layers 0 to 2**, whose single-layer FVU is near or above 1. A
  leading <|endoftext|> does not help (it makes them slightly worse). Without layers 0 to 2 the single-layer KLs still
  sum to 5.4 and 6.4 nats, so no count of ours comes near.
- **Step 6** used one controller design with no tuning. On Qwen3-0.6B its counts end still falling and 5% to 15% above
  step 2's; on Qwen3-1.7B they land within 6% of it. Its misses are on the validation KL, which the controller holds
  only through the running training KL.
- **A fetch deleted the first transcoder results** (a folder without `final.json` was treated as an unfinished run);
  they were run again and reproduce to every printed digit; `merge_runs.sh` was fixed.

#### Cost

| Part | Cost |
|---|---|
| Full-size check (fkc) | $0.30 |
| Transcoders and Qwen-Scope SAEs (A100 80 GB, fkt), machine time | $1.70 |
| Step 4: the published recipe, 8 runs at 40,000 or 20,000 contexts, with their behaviour | $4.36 |
| Step 4: the 160,000-context run | $1.28 |
| Repeats of top-k at 32 and 256 a layer with weights kept | $1.34 |
| Behaviour of the kept checkpoints (4 machines) | $3.16 |
| Probing repeat | $0.90 |
| Step 6: nine pilot runs | $3.70 |
| Downloads and uploads billed per GB, two machines dropped before use | $2.22 |
| Open items (4 Dec): the 1e-4 method seeds 0 and 1 with probing; step 6 on Qwen3-1.7B seeds 0 and 1 | $4.41 |
| Open items: transcoders with a leading token (A100); the first transcoder evaluation run again after the fetch | $2.41 |
| Downloads and uploads of the open items, billed per GB | $1.35 |
| Step 4: seeds 0 and 1 of the published recipe (8 runs with their behaviour; one slow machine dropped) | $4.81 |
| **Total (account balance, $52.45 to $20.51)** | **$31.94** |

The cap was $40. Machine costs are the collectors' estimates; the last row is the balance's remainder. Nothing is
running and no machine is rented.

### Qwen3-8B on the co-author's cluster (5 to 7 Dec 2026)

Run by the co-author with `scripts/cluster/start_here.sh` on 80 GB GPUs; pulled on 7 Dec from the private dataset
`lsae-cluster` (everything but the 25 checkpoints, 116 GB, which stay there). 24 runs, all finished, all from commit
3864c4c with a clean tree and the pinned token file, 5,000 updates each, no failure in the queue logs: the method, top-k
with the correction and the tracked cut-off at 64 and 128 neurons a layer on three seeds, and at 32 and 256 on seed 42.
Their digests and postmortems are in `runs/il8-*` ([runs/INDEX.md](../runs/INDEX.md)); the tables below are generated by
`python scripts/improve_tables.py cluster8`.

**What it shows.** The result of the two smaller models does not carry over as configured.

- **The tracked cut-off is the best arm at every count**: 4.5% to 8.1% below top-k, lower in every seed.
- **The method does not beat top-k** (the pass rule needs 15%): at 128 a layer it is 6.0% lower (every seed lower); at 64
  a layer it is 1.0% and 8.7% lower on two seeds and 55% higher on the third; at 32 it is level and at 256 3.3% lower
  (one seed each). On average it is not lower than the cut-off baseline at any count (one seed at 64 a layer is 4.6%
  lower).
- **Why: the count control fails on this model, and the comparison at K is not a fair reading of the mask.** In the
  first 1,000 updates the count rises to 2.0 to 3.2 times its budget (1.2 to 1.7 on the smaller models), the multiplier
  to 14 to 49 (2 to 9), and the thresholds overshoot to 2.0 to 2.6 times the layer's cut-off (1.2 to 1.4). The
  multiplier holds the count from above only, so nothing brings it back: every method run ends with 11% to 25% fewer
  neurons than its budget and the multiplier at zero, and scoring then scales its thresholds by 0.88 to 0.92 to reach K,
  a point it never trained at. On seed 0 at 64 a layer the overshoot ran away (6.4 times the budget, multiplier 192)
  and the mask collapsed to 46% of its budget.
- **At the count it actually trained at**, the method is 4.7% to 7.8% below top-k and level with the cut-off baseline
  (within 3.5%; seed 42, validation, the baselines interpolated between their counts). So on Qwen3-8B the trained
  thresholds add nothing measurable over the untrained cut-off, where they added 5% to 12% on the smaller models.

**What qualifies it.**

- Nothing was tuned on this model: every arm's correction is at 3e-5 (Qwen3-1.7B's value at 128 a layer), one
  controller setting, 20,000 contexts at 4 an update (5.1 million tokens for a model with about 4 to 5 times the parameters
  of Qwen3-1.7B). No data-order noise line was measured for it.
- **No hypothesis was written before these runs** and the round log has no entry for them, so their postmortems score
  no predictions.
- Three runs ran on H200 cards and finished in 3 hours where the others took 7 on A100s: the cut-off at 128 a layer
  (seed 42) and the method at 64 a layer on seeds 42 and 0. The collapsed run is one of them, so its seed and its
  hardware cannot be told apart; the other two are in line with their A100 neighbours.
- The method's form is frozen. Holding the count from both sides, or letting the method's cut-off follow the batch as
  the baseline's does, would be the obvious repair; both are changes to the form and neither was run.

<!-- generated by scripts/improve_tables.py cluster8: start -->

Run by the co-author on a cluster of 80 GB GPUs with `scripts/cluster/start_here.sh` (commit 3864c4c, 5 to 7 Dec); results from the private dataset `lsae-cluster`. Test KL at exactly K (the same test rows as the other models). Mask arms keep K neurons a token on average over tokens; top-k keeps the same count at every token.

| Neurons a layer | Top-k, by seed (42, 0, 1) | Cut-off, by seed | The method, by seed | Method against top-k, by seed | Mean | Method against the cut-off, by seed | Mean | Cut-off against top-k, mean |
|---|---|---|---|---|---|---|---|---|
| 32 | 0.9018 | 0.8310 | 0.9017 | -0.0% | -0.0% | +8.5% | +8.5% | -7.8% |
| 64 | 0.7162, 0.7197, 0.7210 | 0.6815, 0.6878, 0.6904 | 0.7088, 1.1149, 0.6586 | -1.0%, +54.9%, -8.7% | +15.1% | +4.0%, +62.1%, -4.6% | +20.5% | -4.5% |
| 128 | 0.6150, 0.5846, 0.6062 | 0.5505, 0.5641, 0.5516 | 0.5642, 0.5645, 0.5679 | -8.3%, -3.4%, -6.3% | -6.0% | +2.5%, +0.1%, +2.9% | +1.8% | -7.7% |
| 256 | 0.4819 | 0.4428 | 0.4662 | -3.3% | -3.3% | +5.3% | +5.3% | -8.1% |

Pass rule (lower in every seed and at least 15% lower on average) at 64 and 128 a layer: the method does not beat top-k and is not lower than the cut-off baseline. At 32 and 256 a layer there is one seed.

##### Where the method's runs trained (Qwen3-8B)

The method's multiplier holds the count from above only. Columns: the highest mean count over a window of 50 steps, and the highest multiplier, in the first 1,000 steps; the mean threshold at the end (in units of the layer's cut-off; it starts at 1); the mean count over the last 500 steps, as a share of K; the multiplier at the end; the common scale on the thresholds that scoring solved to reach exactly K (1 means the mask is scored as it trained); validation KL at the count the mask trained at (gate 1, step 5,000) beside its count. For comparison, the same columns on the smaller models (seed 42).

| Run | Highest count in the first 1,000 steps (times K) | Highest multiplier there | Mean threshold at the end | Count over the last 500 steps (share of K) | Multiplier at the end | Scale solved at scoring | Validation KL at its own count | Its own count (share of K) |
|---|---|---|---|---|---|---|---|---|
| Qwen3-8B, 32 a layer, seed 42 | 3.20 | 48.7 | 2.57 | 0.75 | 0.00 | 0.875 | 0.9559 | 0.74 |
| Qwen3-8B, 64 a layer, seed 42 | 2.76 | 31.8 | 2.57 | 0.79 | 0.00 | 0.886 | 0.7436 | 0.78 |
| Qwen3-8B, 64 a layer, seed 0 | 6.41 | 191.8 | 3.64 | 0.46 | 114.13 | 0.707 | 1.1231 | 0.46 |
| Qwen3-8B, 64 a layer, seed 1 | 2.72 | 34.4 | 2.46 | 0.80 | 0.00 | 0.888 | 0.6931 | 0.79 |
| Qwen3-8B, 128 a layer, seed 42 | 2.36 | 22.2 | 2.37 | 0.83 | 0.00 | 0.891 | 0.5912 | 0.82 |
| Qwen3-8B, 128 a layer, seed 0 | 2.37 | 23.2 | 2.38 | 0.83 | 0.00 | 0.896 | 0.5936 | 0.83 |
| Qwen3-8B, 128 a layer, seed 1 | 2.32 | 23.4 | 2.36 | 0.83 | 0.00 | 0.893 | 0.5935 | 0.82 |
| Qwen3-8B, 256 a layer, seed 42 | 1.95 | 14.1 | 1.99 | 0.89 | 0.00 | 0.922 | 0.4793 | 0.88 |
| Qwen3-1.7B, 64 a layer, seed 42 | 1.73 | 8.6 | 1.37 | 0.99 | 0.08 | 0.998 | 0.4724 | 1.00 |
| Qwen3-1.7B, 128 a layer, seed 42 | 1.48 | 5.7 | 1.31 | 1.00 | 0.03 | 0.997 | 0.3475 | 0.99 |
| Qwen3-0.6B, 64 a layer, seed 42 | 1.32 | 3.2 | 1.26 | 1.00 | 0.06 | 1.001 | 0.3576 | 1.00 |
| Qwen3-0.6B, 128 a layer, seed 42 | 1.19 | 2.0 | 1.21 | 1.00 | 0.06 | 1.003 | 0.2827 | 1.00 |

##### The method at the count it trained at, against the baselines at that count (Qwen3-8B, seed 42, validation)

The baselines' validation KL at the gate they train with (the same 400 validation rows as the method's number), interpolated linearly in KL against the logarithm of the count between the four counts run, at the method's own count. One seed; the baselines' curves are of runs each trained at its own K.

| Method trained for | Its own count a layer | Its validation KL there | Top-k at that count | Cut-off at that count | Against top-k | Against the cut-off |
|---|---|---|---|---|---|---|
| 32 a layer | 23.5 | 0.9559 | outside the counts run | outside the counts run | - | - |
| 64 a layer | 50.2 | 0.7436 | 0.7805 | 0.7332 | -4.7% | +1.4% |
| 128 a layer | 105.2 | 0.5912 | 0.6412 | 0.5925 | -7.8% | -0.2% |
| 256 a layer | 225.4 | 0.4793 | 0.5074 | 0.4632 | -5.5% | +3.5% |

<!-- generated by scripts/improve_tables.py cluster8: end -->

#### The count control repaired (7 to 8 Dec 2026)

Asked for by the lead author on 7 Dec with the credit that was left (about $20). Plan, with the diagnosis, the three
explanations and the rules fixed before any run: [2026-12-07-count-control-8b.md](2026-12-07-count-control-8b.md).
The tables below are generated by `python scripts/improve_tables.py repair`.

**Diagnosis (free, from `runs/il8-*/metrics.jsonl`).** On Qwen3-8B at 64 a layer the count is 2.9 times K at step 20
and 3.4 times at step 50 while the mean threshold is 1.00 and 1.04: the thresholds have not moved, the activations
have grown under the correction's first updates, and the method's cut-offs are fixed at calibration. The tracked
cut-off baseline sees the same rise (1.66 times at step 10) and absorbs it by step 100. The multiplier then integrates
the excess to 31 and drives the thresholds to 2.5 times the cut-off, about 2.3 of which only offsets the larger
activations; below K it does nothing, and the thresholds stay there. The same chain is visible, smaller, on
Qwen3-1.7B (1.78 times at step 50, thresholds ending at 1.37) and Qwen3-0.6B (1.38 times, 1.26).

**The one change.** `improve.tracked_form`: the method with `mask.track_cut: 0.05`, so each layer's cut-off moves 5%
of the way, every batch, to the magnitude that would keep K / layers neurons a token on that batch. Thresholds,
kernel, multiplier and rates are unchanged and nothing was tuned; a unit test holds the configs to this one
difference.

**What it shows (seed 42).**

- **The control is repaired on Qwen3-8B.** The count's highest 50-step mean in the first 1,000 steps is 1.24 and 1.20
  times K (2.76 and 2.36 before), the multiplier peaks at 1.7 and 1.4 (31.8 and 22.2), the mean threshold ends at 1.04
  (2.57 and 2.37), and the count over the last 500 steps is 1.00 K (0.79 and 0.83). At 128 a layer the scale solved at
  scoring is 1.000 (0.891).
- **The lead over top-k is back to the smaller models' size**: 11.6% at 64 a layer and 12.7% at 128 (test).
- **The thresholds' gain over the untrained cut-off returns**: 7.1% at 64 a layer and 2.5% at 128. The second passes
  the plan's 2% line narrowly; the tracked cut-off's own seeds span 2.5% at that count.
- **No cost where the method already worked**: +1.3% on Qwen3-0.6B (validation; the line was 1.4%) and -1.5% on
  Qwen3-1.7B at 64 a layer.
- H1 of the plan (drift of the units) is confirmed, H2 (the multiplier itself) refuted, H3 (the thresholds learn
  nothing at this scale) refuted at 64 a layer and not supported at 128.

**What qualifies it.**

- **One seed at every cell.** The pass rule needs three. The collapsed cluster run was seed 0, which was not run
  again, so whether tracking prevents that collapse is not known.
- **The 64-a-layer run on Qwen3-8B has no `final.json`.** Its machine reached its deadline after training and before
  scoring finished: I had sized the deadline from training time and allowed 20 minutes for a scoring that takes 1.75
  hours on this model. Its checkpoint and logs had been fetched; the checkpoint was scored on the second machine by
  `scripts/score_checkpoint.py` with the run's own test scoring, the thresholds as trained and no scale solved (there
  was no time for the bisection). Its count there is 1.001 K. Where both readings exist they agree to 0.15% or better.
  It has no validation KL at exactly K; its validation row is the first 400 validation rows with every arm as trained.
- **Nothing was tuned**, the tracking rate included; the first 20 steps still overshoot (1.66 K at step 10).
- **The three-seed results of this report are of the method without tracking.** Adopting the tracked form as the
  method means running those again; one seed at 64 a layer on each small model says the numbers would move by about
  1%, in either direction.
- The second Qwen3-8B checkpoint was left on its machine (4.8 GB; no credit to fetch it).

<!-- generated by scripts/improve_tables.py repair: start -->

One change from the method: each layer's cut-off moves 5% of the way, every batch, to the magnitude that would keep K / layers neurons a token on that batch (the tracked baseline's own setting; nothing else changed, nothing tuned). KL at exactly K; mask arms keep K neurons a token on average over tokens; top-k keeps the same count at every token. One seed: an indication, not the pass rule.

| Model | Neurons a layer | Split | Top-k + correction | Tracked cut-off + correction | The method | The method, cut-off tracked | Tracked form against the method | Against top-k | Against the tracked cut-off |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B | 64 | validation | 0.4304 | 0.3982 | 0.3605 | 0.3652 | +1.3% | -15.2% | -8.3% |
| Qwen3-0.6B | 64 | test | 0.4282 | 0.3964 | 0.3573 | 0.3601 | +0.8% | -15.9% | -9.2% |
| Qwen3-1.7B | 64 | validation | 0.5480 | 0.5205 | 0.4727 | 0.4655 | -1.5% | -15.0% | -10.6% |
| Qwen3-1.7B | 64 | test | 0.5475 | 0.5191 | 0.4726 | 0.4662 | -1.4% | -14.8% | -10.2% |
| Qwen3-8B | 64 | test; the tracked form as trained, at 1.001 K | 0.7162 | 0.6815 | 0.7088 | 0.6329 | -10.7% | -11.6% | -7.1% |
| Qwen3-8B | 64 | validation, the first 400 rows, every arm as trained; the tracked form at 1.000 K | 0.7141 | 0.6805 | 0.7436 (at 0.78 K) | 0.6362 | - | -10.9% | -6.5% |
| Qwen3-8B | 128 | validation | 0.6140 | 0.5558 | 0.5683 | 0.5387 | -5.2% | -12.3% | -3.1% |
| Qwen3-8B | 128 | test | 0.6150 | 0.5505 | 0.5642 | 0.5370 | -4.8% | -12.7% | -2.5% |

The count's control (columns as in "Where the method's runs trained"):

| Run | Highest count in the first 1,000 steps (times K) | Highest multiplier there | Mean threshold at the end | Count over the last 500 steps (share of K) | Multiplier at the end | Scale solved at scoring | Validation KL at its own count | Its own count (share of K) |
|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B, 64 a layer, the method | 1.32 | 3.2 | 1.26 | 1.00 | 0.06 | 1.001 | 0.3576 | 1.00 |
| Qwen3-0.6B, 64 a layer, cut-off tracked | 1.09 | 0.6 | 0.98 | 1.00 | 0.16 | 1.003 | 0.3611 | 1.00 |
| Qwen3-1.7B, 64 a layer, the method | 1.73 | 8.6 | 1.37 | 0.99 | 0.08 | 0.998 | 0.4724 | 1.00 |
| Qwen3-1.7B, 64 a layer, cut-off tracked | 1.10 | 0.9 | 0.99 | 1.00 | 0.21 | 1.001 | 0.4626 | 1.00 |
| Qwen3-8B, 64 a layer, the method | 2.76 | 31.8 | 2.57 | 0.79 | 0.00 | 0.886 | 0.7436 | 0.78 |
| Qwen3-8B, 64 a layer, cut-off tracked | 1.24 | 1.7 | 1.04 | 1.00 | 0.19 | not solved | 0.6362 | 1.00 |
| Qwen3-8B, 128 a layer, the method | 2.36 | 22.2 | 2.37 | 0.83 | 0.00 | 0.891 | 0.5912 | 0.82 |
| Qwen3-8B, 128 a layer, cut-off tracked | 1.20 | 1.4 | 1.04 | 1.00 | 0.12 | 1.000 | 0.5386 | 1.00 |

Scored from its checkpoint by `scripts/score_checkpoint.py` (the machine reached its deadline after training and before the run's own scoring finished; the same scoring function on the same test rows, with the thresholds as trained and no scale solved, for lack of time): the tracked form on Qwen3-8B at 64 a layer. Where both were scored, the two readings agree: Qwen3-0.6B at 64 a layer 0.3596 as trained against 0.3601 at exactly K; Qwen3-1.7B at 64 a layer 0.4658 as trained against 0.4662 at exactly K; Qwen3-8B at 128 a layer 0.5369 as trained against 0.5370 at exactly K.

<!-- generated by scripts/improve_tables.py repair: end -->

**Cost.** $19.76 of the $20.46 credit: the small check $1.04 (one RTX 4090, 2.4 hours); the 64-a-layer run $8.00
(A100 80 GB at $0.89 an hour, to its 9-hour deadline); the 128-a-layer run and the scoring of the other checkpoint
$10.50 (A100 80 GB at $1.05 an hour, 10 hours); the rest downloads and uploads. About $1.80 of it is the price of
the deadline mistake (the first machine's hour and a half of scoring that was lost, and half an hour of the second
machine to score that checkpoint). The
account holds $0.70 and lists no machine.

### Qwen3-8B and Qwen3-14B in one stable recipe (8 to 9 Dec 2026)

Asked for by the lead author on 8 Dec: "I want the paper to have Qwen3-8B and also 14B. There are $50 of credits
left, ensure our method is the best for both 8B and 14B. I will ask my co-author for the cluster after." Plan, with how
the request was read and the rules: [2026-12-08-large-models.md](2026-12-08-large-models.md). The tables below are
generated by `python scripts/refresh_report.py --only stable14 stable8`.

**What the credit was for.** The three-seed tables of both models will come from the cluster; $50 is about ten runs
at these sizes. It was spent on three things that had to be true before cluster time is used: that Qwen3-14B runs at
all on an 80 GB card, that both models train without incident, and that on one seed the method is the best arm. It
was not read as licence to tune the method and not the baselines, or to choose on test data.

**Qwen3-14B on an 80 GB card.** It ran out of memory at the first update on 29 Nov. Three causes, none of which
changes what is trained (`improve.large_configs`; tests hold each to the default path):

- Adam's default step makes a temporary of the parameters' size (8.4 GB for the correction). `optim.fused: true`.
- The probe held two copies of every parameter. `log.probe.lean: true` keeps none of the correction.
- The forward pass takes each layer's matrix as `parameter[layer]` of a stack of 40, and autograd's route for that
  makes, at every layer of the backward pass, a zero tensor the size of the whole stack (3.9 GiB, 80 times a pass,
  and 11.7 GiB held beside the gradients). `trainable.slice_gradients: true` adds each layer's gradient straight
  into the parameter's.

With the frozen model in half precision the peak is 66.5 to 71.1 GiB and an update takes 2.2 seconds on an A100.

**Outlier updates, and the clip.** The first four Qwen3-14B runs were stopped by hand within 1,050 updates. At 3e-5 the method and the
tracked cut-off both passed 3 nats at steps 605 and 608, from 0.8 (the cut-off for 3 updates, the method for 185). At
2e-5 the method passed 3 nats at step 807 and reached 19.3 at step 841, one update after a gradient norm of 631
(median 4.9); the cut-off met 1,483 and 713 at steps 857 and 859 and was stopped. So the rate moved the event and
did not remove it. The logs of every model show the cause once looked for: about one update in a thousand has a
gradient 20 to 200 times the median (atypical contexts: Japanese text, lists of user names and numbers, rosters,
code), and no run here clipped its gradient. Adam turns one such gradient into a step of about 2 times the rate on
every entry it touches, in one direction, and about 20 times the rate over the next ten updates. On Qwen3-0.6B and
1.7B nothing follows such an update. **On Qwen3-8B, 6 of the 16 baseline runs of 5 Dec went through a 50-step window
above 2 nats**: five of top-k's eight and one of the cut-off's. In five of the six the first step above 3 nats comes
within 15 updates of a gradient norm of 262 to 1,210 (medians under 10; the count is at K throughout, so this is
the correction's step and has nothing to do with a count). Two runs of the method without tracking went through
such windows too; theirs belong to the count's control (below). The change, for every arm:
`optim.max_grad_norm: 10`, the plain clip of an update's gradient norm, two to three times the median.
Under it none of the seven runs that trained to the end has a 50-step window above 1.2 nats after step 100.

**The stable recipe** (`improve.large_configs(recipe="stable")`, run names with `-clip10`): the method with its
cut-off tracked; every arm clipped at 10; the frozen model in half precision; the three memory settings; no averaged
thresholds; the correction at 3e-5 on Qwen3-8B and 2e-5 on Qwen3-14B for every arm (neither tuned; 2e-5 was taken
after 3e-5 broke, before the cause was known). On Qwen3-8B a run takes 2.1 to 2.7 hours of training on an A100 and
46 GiB, against 7.25 hours in the first recipe.

**What it shows.**

- **Qwen3-14B, seed 42: the method is below the tracked cut-off at both counts run.** Test KL at exactly K 0.6616
  against 0.7020 at 64 a layer (5.8% lower) and 0.5201 against 0.5675 at 128 (8.4% lower); validation 5.7% and 8.5%.
  The count holds (1.00 K over the last 500 steps, scale at scoring 1.003, multiplier never above 1.0). Top-k has
  not run on this model.
- **Qwen3-8B, seed 42, 128 a layer: the stable recipe reproduces the method's result** (0.5390 against 0.5370 in
  the first recipe) in 2.74 hours of training against 7.25. The cut-off's run in the stable recipe was lost after
  its last training step (its host restarted the container). Its training KL over the last 500 updates is 0.5800
  against the method's 0.5499 (the method 5.2% lower); on Qwen3-14B that quantity gave the test difference.
- **Qwen3-8B, seed 0, 64 a layer: the cell that collapsed holds its budget.** 0.6438 on test (1.1149 when it
  collapsed), against the first-recipe baselines of that seed: 10.5% below top-k (0.7197) and 6.4% below the
  tracked cut-off (0.6878). Count peak 1.27 K (6.41 before), multiplier peak 1.7 (192), scale 0.999 (0.707).
- **The collapse was the count's failure alone.** At the updates where the collapsed run met gradient norms of 658
  and 1,803, the tracked run's are 4 to 7 on the same batches. Those gradients came out of the collapsed run's own
  state (multiplier at 33, the penalty several times the KL, thresholds at twice the cut-off).
- **Every arm fits an 80 GB card on Qwen3-14B**: short runs of top-k at 128 a layer (66.5 GiB) and of the three
  arms at 256 (66.5, 69.2, 71.1).
- **The downstream tasks run at these sizes**, after one fix: at 8,192 tokens a batch the masked Qwen3-14B ran out
  of GPU memory in the benchmark passes; at 2,048 the same pass takes 6 minutes and 41 GiB. On Qwen3-8B the whole
  of it ran in one go in 10 minutes. One arm on one cell has scores (the method on Qwen3-8B, seed 0, 64 a layer);
  with no baseline beside them they say nothing yet.

**What qualifies it.**

- **One seed a cell, and top-k has not run clipped on either model.** "The method is the best arm" is shown against
  the tracked cut-off on Qwen3-14B (two counts) and, on Qwen3-8B in this recipe, against no baseline with a test
  score. Top-k has been the weakest arm at every count on every model so far; that it is here too is an assumption
  until the cluster's runs.
- **The first-recipe leads over top-k on Qwen3-8B are probably overstated.** Five of top-k's eight unclipped runs
  went through an excursion. Its two at 128 a layer that did not scored 0.5846 and 0.6062; the method's 0.5390 is
  7.8% below the lower. Expect 8% to 10% in the stable recipe where the report of 8 Dec has 11.6% and 12.7%.
- **The stable recipe may cost the cut-off baseline something on Qwen3-8B.** Its training KL ends 2.8% higher than
  in the first recipe (one run each; its seeds span 2.5%), while the method's is unchanged. Against the better of
  the cut-off's two recipes the method's margin at 128 a layer on seed 42 is 2.1% to 2.5%; that is the thin spot,
  and about the size of the baseline's spread across seeds.
- **The gain over the cut-off is smaller at 64 a layer than at 128 on Qwen3-14B** (5.8% against 8.4%), the reverse
  of the three smaller models. One seed.
- **The recipe for Qwen3-14B was found on Qwen3-14B's own seed-42 training curves**: three changes in one night
  (the rate, then the clip, each after a run failed). No run had finished when they were made and every arm takes
  each, so it is not tuning for a lower KL, but it is not a recipe fixed in advance either.
- **The pass rule of this report (lower in every seed and at least 15% lower on average) is not expected to be met
  on either large model.** What these runs can support is "the lowest KL of the three arms".
- **The three-seed results on the small models are of the method without tracking and without a clip.**
- The seed-0 run's logit difference kept on MCQA is 0.029 (0.670 on IOI); every small-model run kept 0.9 or more.
  Not understood, and not interpreted until a baseline is scored the same way.

**The cluster.** `bash scripts/cluster/start_here.sh` runs all of it: 72 runs (three arms, 32, 64, 128 and 256
neurons a layer, three seeds, two models), each followed by its downstream tasks, with everything uploaded to the
private dataset. The instruction for whoever runs it is `scripts/cluster/README.md`. Its check, a real start, status
and stop were run on a rented A100 at the final code; a second agent with no context dry-ran the instruction and
its 25 findings were fixed. Not tested: the Docker and Apptainer paths, the upload from today's code, the Slurm
template.

**Mistakes of mine.** (1) I read the collapsed run's gradients of 658 and 1,803 as outlier batches and wrote that
into the plan, a postmortem, a hypothesis and the paper draft; the seed-0 run showed they were the collapse's own.
Corrected in each place. (2) I gave the size of Adam's step after an outlier gradient as 3.2 times the rate; at the
steps in question it is about 2 (the start-up correction of the second moment). (3) A Qwen3-8B run was lost to a
host restart and the machine then billed idle for an hour, because the collector prints the same line for a run
being scored and a dead one. (4) The downstream evaluation went into the cluster script after only its short form
had run at these sizes; the full-size run then failed on memory after 75 minutes, 25 minutes after I had told the
lead author the script was ready. The fix was pushed 3 minutes after the failure and confirmed at full size 6
minutes later. (5) A check's short run, fetched under a real run's name, entered a generated table for one
regeneration (KL 3.68); the check's runs now have names of their own and the table ignores short runs.

**Cost.** $46.05 of the $50.69 credit; $4.64 is left and no machine is listed. About $4.80 of it went to the run
that was lost, and about $3.10 to validating the cluster script and the downstream evaluation at full size.

<!-- generated by scripts/improve_tables.py stable14: start -->

#### Qwen3-14B in the stable recipe (40 layers of 17,408 neurons; 20,000 contexts, four batches of one context an update; every arm's correction at 2e-5, every update's gradient norm clipped at 10)

The frozen model in half precision; the method with its cut-off following the batch. KL at exactly K; mask arms keep K neurons a token on average over tokens; top-k keeps the same count at every token. A cell is empty until its run has finished.

| Neurons a layer | Seed | Split | Top-k + correction | Tracked cut-off + correction | The method, cut-off tracked | Method against top-k | Method against the tracked cut-off | Tracked cut-off against top-k |
|---|---|---|---|---|---|---|---|---|
| 64 | 42 | validation | - | 0.6974 | 0.6576 | - | -5.7% | - |
| 64 | 42 | test | - | 0.7020 | 0.6616 | - | -5.8% | - |
| 128 | 42 | validation | - | 0.5659 | 0.5180 | - | -8.5% | - |
| 128 | 42 | test | - | 0.5675 | 0.5201 | - | -8.4% | - |

The count's control and the run's health (columns as in "Where the method's runs trained"; windows of 50 steps; the gradient norm is an update's before the clip):

| Run | Highest count in the first 1,000 steps (times K) | Highest multiplier there | Mean threshold at the end | Count over the last 500 steps (share of K) | Multiplier at the end | Scale solved at scoring | Validation KL at its own count | Its own count (share of K) | Highest 50-step mean of the training KL after step 100 (nats) | Median and highest gradient norm after step 100 | Share of updates clipped | Peak memory (GiB) | Hours of training |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-14B, 64 a layer, seed 42, tracked cut-off + correction | 1.16 | - | 1.00 | 1.00 | - | 1.005 | 0.6984 | 1.01 | 1.07 | 3.8, 201 | 0.014 | 71.1 | 3.96 |
| Qwen3-14B, 64 a layer, seed 42, the method, cut-off tracked | 1.16 | 1.0 | 1.08 | 1.00 | 0.18 | 1.003 | 0.6616 | 1.01 | 1.19 | 3.7, 656 | 0.043 | 69.2 | 4.13 |
| Qwen3-14B, 128 a layer, seed 42, tracked cut-off + correction | 1.11 | - | 1.00 | 1.00 | - | 1.004 | 0.5660 | 1.01 | 0.89 | 3.8, 670 | 0.027 | 71.1 | 3.83 |
| Qwen3-14B, 128 a layer, seed 42, the method, cut-off tracked | 1.11 | 0.7 | 1.05 | 1.00 | 0.09 | 1.003 | 0.5206 | 1.01 | 0.95 | 3.6, 140 | 0.021 | 69.2 | 3.90 |

<!-- generated by scripts/improve_tables.py stable14: end -->

<!-- generated by scripts/improve_tables.py stable8: start -->

#### Qwen3-8B in the stable recipe (36 layers of 12,288 neurons; 20,000 contexts, two batches of two contexts an update; every arm's correction at 3e-5, every update's gradient norm clipped at 10)

The frozen model in half precision; the method with its cut-off following the batch. KL at exactly K; mask arms keep K neurons a token on average over tokens; top-k keeps the same count at every token. A cell is empty until its run has finished.

| Neurons a layer | Seed | Split | Top-k + correction | Tracked cut-off + correction | The method, cut-off tracked | Method against top-k | Method against the tracked cut-off | Tracked cut-off against top-k |
|---|---|---|---|---|---|---|---|---|
| 64 | 0 | validation | - | - | 0.6484 | - | - | - |
| 64 | 0 | test | - | - | 0.6438 | - | - | - |
| 128 | 42 | validation | - | - | 0.5419 | - | - | - |
| 128 | 42 | test | - | - | 0.5390 | - | - | - |

The count's control and the run's health (columns as in "Where the method's runs trained"; windows of 50 steps; the gradient norm is an update's before the clip):

| Run | Highest count in the first 1,000 steps (times K) | Highest multiplier there | Mean threshold at the end | Count over the last 500 steps (share of K) | Multiplier at the end | Scale solved at scoring | Validation KL at its own count | Its own count (share of K) | Highest 50-step mean of the training KL after step 100 (nats) | Median and highest gradient norm after step 100 | Share of updates clipped | Peak memory (GiB) | Hours of training |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-8B, 64 a layer, seed 0, the method, cut-off tracked | 1.27 | 1.7 | 1.04 | 1.00 | 0.14 | 0.999 | 0.6485 | 1.00 | 1.16 | 3.7, 254 | 0.016 | 45.7 | 2.17 |
| Qwen3-8B, 128 a layer, seed 42, the method, cut-off tracked | 1.22 | 1.4 | 1.03 | 1.00 | 0.10 | 0.999 | 0.5418 | 1.00 | 0.90 | 3.9, 519 | 0.013 | 45.7 | 2.74 |

Qwen3-8B's stable-recipe runs beside the first recipe's runs of the same seed (test KL at exactly K; the first recipe is not clipped and has the frozen model in single precision; "as trained" is a run scored from its checkpoint with no scale solved, its count within 0.2% of K):

| Neurons a layer | Seed | Top-k, first recipe | Tracked cut-off, first recipe | The method, cut-off not tracked, first recipe | The method, cut-off tracked, first recipe | The method, cut-off tracked, stable recipe | Stable method against first-recipe top-k | Stable method against first-recipe cut-off | Stable method against its first-recipe run |
|---|---|---|---|---|---|---|---|---|---|
| 64 | 0 | 0.7197 | 0.6878 | 1.1149 | - | 0.6438 | -10.5% | -6.4% | - |
| 128 | 42 | 0.6150 | 0.5505 | 0.5642 | 0.5370 | 0.5390 | -12.3% | -2.1% | +0.4% |

The training KL over a run's last 500 updates (nats; the contexts are new to the run, and no scoring is involved; the one reading of a run that trained to its last step and has no score):

| Neurons a layer | Seed | Arm | First recipe | Stable recipe | Stable against first | Scored in the stable recipe |
|---|---|---|---|---|---|---|
| 64 | 0 | Top-k + correction | 0.7288 | - | - | - |
| 64 | 0 | Tracked cut-off + correction | 0.6931 | - | - | - |
| 64 | 0 | The method, cut-off tracked | - | 0.6498 | - | yes |
| 128 | 42 | Top-k + correction | 0.6280 | - | - | - |
| 128 | 42 | Tracked cut-off + correction | 0.5644 | 0.5800 | +2.8% | no |
| 128 | 42 | The method, cut-off tracked | 0.5472 | 0.5499 | +0.5% | yes |

<!-- generated by scripts/improve_tables.py stable8: end -->

### Cross-run table (seed 42; validation; columns defined in `runs/SCHEMA.md`)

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

### Rounds, in one line each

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

### What differs from the brief, and caveats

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

### Cost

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


## Appendix B: earlier reports, archived

These cover the project's earlier phases (the sparse-autoencoder tests T1 to T5, the controller and dead-latent work, the first neuron-mask runs). Their content is not repeated here; each file is unchanged in the archive.

| File | Title |
|---|---|
| `reports/archive/2026-11-12-t1.md` | T1. Controlled single-layer grid |
| `reports/archive/2026-11-12-t2.md` | T2. Offline cross-layer allocation check |
| `reports/archive/2026-11-12-t3.md` | T3. Neuron-basis pilot |
| `reports/archive/2026-11-12-t4.md` | T4. Reproduce a published miss |
| `reports/archive/2026-11-12-t5.md` | T5. Toy faithfulness test |
| `reports/archive/2026-11-12-week1-decision.md` | Week-1 decision report |
| `reports/archive/2026-11-13-screen.md` | Small-scale screen: ways to keep the Lagrangian formulation |
| `reports/archive/2026-11-15-controller-stages-1-2.md` | Threshold controller: stages 1 and 2 of the plan of 2026-11-14 |
| `reports/archive/2026-11-15-pythia-stage-3.md` | Pythia tests: stage 3 of the plan of 2026-11-14 |
| `reports/archive/2026-11-16-dead-latents-step-1.md` | Dead latents and the warm start's lead: step 1, from stage 4's logs |
| `reports/archive/2026-11-16-threshold-plan-results.md` | Results of the plan of 2026-11-14: threshold controller, free gate under KL, cross-layer gate |
| `reports/archive/2026-11-17-dead-latents-interim.md` | Dead latents and the warm start's lead: interim report |
| `reports/archive/2026-11-17-gate-0.md` | Gate 0: reads and the timing pilot |
| `reports/archive/2026-11-18-decision.md` | The gates so far, and the decision they lead to |
| `reports/archive/2026-11-18-gate-3.md` | Gate 3: Qwen2.5-1.5B |
| `reports/archive/2026-11-18-gate-4-pilot.md` | Gate 4: the downstream pilot on IOI |
| `reports/archive/2026-11-18-gates-1-2.md` | Gates 1 and 2: strong baselines, and what produces the gain |
| `reports/archive/2026-11-19-final-matrix-qwen.md` | Final run matrix, rented part: the ablation grid on Qwen2.5-0.5B, and price reads on three models |
| `reports/archive/2026-11-19-summary-and-icml-assessment.md` | The neuron-basis plan in one document: what was run, what it shows, what is left, and ICML 2027 |
| `reports/archive/2026-11-20-drift-and-joint.md` | The drift check and the joint correction test |
| `reports/archive/2026-11-21-drift-diagnosis.md` | Why the learned mask drifts on Qwen2.5 at high shares |
| `reports/archive/2026-11-24-rate-choice-and-fair-test.md` | The rate choice in every cell, and the fair correction test |
| `reports/archive/2026-11-25-all-arms.md` | Every arm run under the neuron plans, by model and share |
| `reports/archive/2026-11-25-five-checks.md` | The five checks before stage B and stage C |
| `reports/archive/2026-11-25-pause.md` | Pause report: Part 1 through its fix pilots, stage A, and stage C's design check |
| `reports/archive/2026-11-26-qwen3.md` | Qwen3-0.6B and Qwen3-1.7B: four methods at four shares, the count for a fixed KL, sparse probing |
| `reports/archive/2026-12-09-sae-methods-on-neurons.md` | Why SAE and transcoder methods do not transfer trivially to MLP neurons: the mechanism |

## Appendix C: plans, archived

| File | Title |
|---|---|
| `plans/archive/2026-11-14-threshold-controller-and-free-gate.md` | Threshold controller, free gate under KL, and cross-layer gate: the plan |
| `plans/archive/2026-11-16-dead-latents-and-the-warm-start-lead.md` | Dead latents and the warm start's lead: the plan |
| `plans/archive/2026-11-17-icml-neuron-basis.md` | A sparsity budget for the neuron basis: detailed plan to the 18 Dec decision |
| `plans/archive/2026-11-24-one-run.md` | One run: the neuron-mask plan of 23 Nov, executed without stops |
| `plans/archive/2026-11-25-before-b-and-c.md` | Five checks before stage B and stage C (lead author, 25 Nov) |
| `plans/archive/2026-11-25-qwen3.md` | Qwen3-0.6B and Qwen3-1.7B: four methods at four shares, sparse probing, and the count for a fixed KL |
| `plans/archive/2026-11-27-improvement-loop-log.md` | Improvement loop: round log |
| `plans/archive/2026-11-27-improvement-loop-report.md` | Learned neuron mask + trained correction against top-k + trained correction: final report |
| `plans/archive/2026-11-27-improvement-loop-state.md` | Improvement loop: state (updated 1 Dec 2026, 14:50 UTC) |
| `plans/archive/2026-11-27-improvement-loop-tables.md` | Improvement loop: tables |
| `plans/archive/2026-11-27-improvement-loop.md` | Improvement loop: learned mask + trained correction |
| `plans/archive/2026-12-03-fixed-kl-and-task-behaviour-log.md` | Fixed-KL and task behaviour: log |
| `plans/archive/2026-12-03-fixed-kl-and-task-behaviour-state.md` | Fixed-KL and task behaviour: state (updated 4 Dec 2026, 07:15 UTC) |
| `plans/archive/2026-12-03-fixed-kl-and-task-behaviour-tables.md` |  |
| `plans/archive/2026-12-03-fixed-kl-and-task-behaviour.md` | Fixed-KL comparison and task behaviour for the learned neuron mask |
| `plans/archive/2026-12-03-fixed-kl-summary.md` | Fixed-KL comparison and task behaviour: summary (3 Dec 2026) |
| `plans/archive/2026-12-07-count-control-8b-state.md` | Count control on Qwen3-8B: state (8 Dec 2026, 13:50 UTC) |
| `plans/archive/2026-12-07-count-control-8b.md` | The method's count control on Qwen3-8B: diagnosis and one repair (7 Dec 2026) |
| `plans/archive/2026-12-08-large-models-state.md` | Large models: state (9 Dec 2026, 10:05 UTC): done |
| `plans/archive/2026-12-08-large-models.md` | Qwen3-8B and Qwen3-14B in the paper: what $50 can settle before the cluster (8 Dec 2026) |
| `plans/archive/Neuron mask plan fix high-share training, then test usefulness.md` | Neuron mask plan: fix high-share training, then test usefulness |
| `plans/archive/sound-evaluation-methods-2026.md` | Sound evaluation methods for sparse features and neurons (2026) |
