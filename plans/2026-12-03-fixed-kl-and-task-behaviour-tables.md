## Active neurons a layer needed to reach a reference's KL

Test KL. Mask arms keep K neurons a token on average over tokens; top-k keeps the same count at every token. Each cell is the count at which the arm's three-seed mean curve reaches the target, interpolated linearly in KL against the logarithm of the count between the counts run (32, 64, 128, 256 a layer); in brackets the range over the three seeds, each seed's own curve interpolated the same way. "Outside the counts run" is not extrapolated.

| Model | Reference | Target KL | Top-k + trained correction (tuned; same count at every token) | Tracked cut-off + trained correction | The method | The method against tuned top-k |
|---|---|---|---|---|---|---|
| Qwen3-0.6B | Tuned top-k + trained correction at 64 a layer | 0.4310 | 64 (63 to 65) | 53 (52 to 55) | 38 (37 to 40) | 0.60 times the count |
| Qwen3-0.6B | Tuned top-k + trained correction at 128 a layer | 0.3317 | 128 (125 to 133) | 106 (105 to 107) | 85 (81 to 91) | 0.66 times the count |
| Qwen3-0.6B | Transcoders mwhanna/qwen3-0.6b-transcoders-lowl0 as released (1248 active features a token, 44.6 a layer) | 8.5959 | outside the counts run | outside the counts run | outside the counts run | - |
| Qwen3-1.7B | Tuned top-k + trained correction at 64 a layer | 0.5632 | 64 (60 to 67) | 55 (52 to 58) | 43 (43 to 43) | 0.67 times the count |
| Qwen3-1.7B | Tuned top-k + trained correction at 128 a layer | 0.4093 | 128 (126 to 134) | 109 (107 to 111) | 92 (90 to 95) | 0.72 times the count |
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

## Top-k + trained correction as published (step 4), seed 42

Validation KL at exactly K (what is chosen on) and test KL; both arms keep the same count at every token. The FVU is the training loss's mean per-layer term over the last 10% of logged steps (the tuned baseline does not train on it). The comparator at each count is the lower validation KL of the published forms and the tuned baseline; the published version replaces it only if lower by more than the one-seed noise line (4.3% on Qwen3-0.6B, 14% on Qwen3-1.7B).

| Model | Neurons a layer | Arm | Validation KL | Test KL | Against tuned, validation | FVU (training, last 10%) | KL weight (last 10%) |
|---|---|---|---|---|---|---|---|
| Qwen3-0.6B | 64 | Tuned top-k + trained correction | 0.4304 | 0.4282 | - | - | - |
| Qwen3-0.6B | 64 | Published top-k, re-mixing and offset | not run | | | | |
| Qwen3-0.6B | 64 | Published top-k, re-mixing, bypass and offset | not run | | | | |
| Qwen3-0.6B | 64 | Reading | tuned top-k stays the comparator | | | | |
| Qwen3-0.6B | 128 | Tuned top-k + trained correction | 0.3339 | 0.3303 | - | - | - |
| Qwen3-0.6B | 128 | Published top-k, re-mixing and offset | not run | | | | |
| Qwen3-0.6B | 128 | Published top-k, re-mixing, bypass and offset | not run | | | | |
| Qwen3-0.6B | 128 | Reading | tuned top-k stays the comparator | | | | |
| Qwen3-1.7B | 64 | Tuned top-k + trained correction | 0.5480 | 0.5475 | - | - | - |
| Qwen3-1.7B | 64 | Published top-k, re-mixing and offset | not run | | | | |
| Qwen3-1.7B | 64 | Published top-k, re-mixing, bypass and offset | not run | | | | |
| Qwen3-1.7B | 64 | Reading | tuned top-k stays the comparator | | | | |
| Qwen3-1.7B | 128 | Tuned top-k + trained correction | 0.4049 | 0.4063 | - | - | - |
| Qwen3-1.7B | 128 | Published top-k, re-mixing and offset | not run | | | | |
| Qwen3-1.7B | 128 | Published top-k, re-mixing, bypass and offset | not run | | | | |
| Qwen3-1.7B | 128 | Reading | tuned top-k stays the comparator | | | | |

## The public dictionaries as released (step 3)

Our test rows (41,000 to 43,000 of the OpenWebText token file, the first position of each context not scored). Transcoders replace every MLP at once with no error term; a feature is active when its ReLU output is above zero. Reconstruction error: each layer's FVU with that layer alone replaced, on the unmodified model's MLP input (first 64 test contexts).

| Model | Transcoders | Features a layer | Active features a token (all layers) | a layer, mean (lowest to highest layer) | KL | Loss increase | Top-1 agreement | Reconstruction error, mean (lowest to highest layer) |
|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B | mwhanna/qwen3-0.6b-transcoders-lowl0 | 163,840 | 1248 | 44.6 (3.3 to 160.1) | 8.5959 | 8.2568 | 0.022 | 0.583 (0.320 to 1.242) |
| Qwen3-1.7B | mwhanna/qwen3-1.7b-transcoders-lowl0 | 163,840 | 570 | 20.4 (0.9 to 80.8) | 11.7012 | 11.6546 | 0.031 | 0.511 (0.278 to 1.227) |

Qwen-Scope SAEs on Qwen3-1.7B-Base, **a reference only, across checkpoints**: they were trained on the Base checkpoint and are measured against it; each replaces the residual stream after one layer (no error term), where our arms replace every MLP of the post-trained checkpoint.

| SAE | Layer (depth) | Active features a token | KL | Loss increase | Top-1 agreement |
|---|---|---|---|---|---|
| Qwen/SAE-Res-Qwen3-1.7B-Base-W32K-L0_50 | 7 (25%) | 50.0 | 1.5699 | 1.5496 | 0.438 |
| Qwen/SAE-Res-Qwen3-1.7B-Base-W32K-L0_50 | 14 (50%) | 50.0 | 1.0708 | 1.0510 | 0.517 |
| Qwen/SAE-Res-Qwen3-1.7B-Base-W32K-L0_50 | 21 (75%) | 50.0 | 0.2784 | 0.2675 | 0.750 |
| Qwen/SAE-Res-Qwen3-1.7B-Base-W32K-L0_100 | 7 (25%) | 100.0 | 1.3988 | 1.3783 | 0.453 |
| Qwen/SAE-Res-Qwen3-1.7B-Base-W32K-L0_100 | 14 (50%) | 100.0 | 0.9668 | 0.9533 | 0.534 |
| Qwen/SAE-Res-Qwen3-1.7B-Base-W32K-L0_100 | 21 (75%) | 100.0 | 0.1787 | 0.1696 | 0.800 |

## Task behaviour at equal count (step 5)

Every MLP replaced at once. Mask arms keep K neurons a token on average over tokens; top-k keeps the same count at every token. Mean over the seeds with kept weights (42, 0, 1 at 64 and 128 a layer; 0 and 1 at 32 and 256). Agreement: the share of rows where the arm picks the unmodified model's answer. Logit difference kept: the mean logit difference with every MLP replaced over the unmodified model's (1 is the model's behaviour). Readings pair the seeds: ahead or behind only if so in every seed (the number of seeds in brackets).

Unmodified Qwen3-0.6B: arc_easy 0.609, hellaswag 0.478, mmlu 0.400; IOI logit difference 6.02, MCQA 3.55; second text loss 3.503 nats.

### Qwen3-0.6B

| Measure | Neurons a layer | Top-k + correction | Cut-off + correction | The method | Method against top-k | Method against cut-off |
|---|---|---|---|---|---|---|
| KL (test rows) | 64 | - | - | 0.3573 | - | - |
| Loss increase | 64 | - | - | 0.1634 | - | - |
| Top-1 agreement | 64 | - | - | 0.6912 | - | - |
| KL, second text | 64 | - | - | 0.4345 | - | - |
| Loss increase, second text | 64 | - | - | 0.2435 | - | - |
| Top-1 agreement, second text | 64 | - | - | 0.6709 | - | - |
| ARC-Easy accuracy | 64 | - | - | 0.5274 | - | - |
| ARC-Easy agreement | 64 | - | - | 0.7062 | - | - |
| HellaSwag accuracy | 64 | - | - | 0.3760 | - | - |
| HellaSwag agreement | 64 | - | - | 0.7880 | - | - |
| MMLU accuracy | 64 | - | - | 0.3280 | - | - |
| MMLU agreement | 64 | - | - | 0.4960 | - | - |
| IOI logit difference kept | 64 | - | - | 0.9206 | - | - |
| MCQA logit difference kept | 64 | - | - | 0.2603 | - | - |
| KL p50 | 64 | - | - | 0.2314 | - | - |
| KL p90 | 64 | - | - | 0.7578 | - | - |
| KL p99 | 64 | - | - | 2.2561 | - | - |

### Qwen3-1.7B

| Measure | Neurons a layer | Top-k + correction | Cut-off + correction | The method | Method against top-k | Method against cut-off |
|---|---|---|---|---|---|---|

## Task behaviour at equal KL (step 5)

Each arm at the count where its test KL reaches the target (tuned top-k's three-seed test mean at 64 or 128 a layer), every measure interpolated linearly in the logarithm of the count between the two counts either side, seed by seed. Mask arms keep K neurons a token on average over tokens. A seed enters a cell only when it has kept weights at both counts either side (seed 42 only between 64 and 128). Readings pair the seeds.

### Qwen3-0.6B

| Measure | Target | Top-k + correction | Cut-off + correction | The method | Method against top-k | Method against cut-off |
|---|---|---|---|---|---|---|

### Qwen3-1.7B

| Measure | Target | Top-k + correction | Cut-off + correction | The method | Method against top-k | Method against cut-off |
|---|---|---|---|---|---|---|

## Per-token KL and agreement by the count a token received (step 5)

Test rows, every scored token. The count is the token's number of kept neurons summed over the 28 layers; tokens are ranked by it and cut into ten equal groups (ties broken at random). Top-k gives every token the same count and has one group. Mean over the seeds with kept weights.

| Model | Neurons a layer | Arm | Decile of the count | Count a token (mean) | KL p50 | KL p90 | KL p99 | Top-1 agreement |
|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B | 64 | The method | all | 1794 | 0.2314 | 0.7578 | 2.2561 | 0.691 |
| | | | 1 | 1154 | 0.1804 | 0.5680 | 1.5194 | 0.686 |
| | | | 2 | 1388 | 0.1920 | 0.5864 | 1.6076 | 0.705 |
| | | | 3 | 1526 | 0.2041 | 0.6125 | 1.5961 | 0.707 |
| | | | 4 | 1634 | 0.2110 | 0.6255 | 1.6162 | 0.706 |
| | | | 5 | 1727 | 0.2184 | 0.6434 | 1.7289 | 0.707 |
| | | | 6 | 1817 | 0.2316 | 0.6838 | 1.7451 | 0.703 |
| | | | 7 | 1911 | 0.2408 | 0.7206 | 1.9649 | 0.694 |
| | | | 8 | 2022 | 0.2618 | 0.7959 | 2.1975 | 0.683 |
| | | | 9 | 2179 | 0.2946 | 0.9411 | 2.6404 | 0.665 |
| | | | 10 | 2580 | 0.3765 | 1.4708 | 4.0075 | 0.657 |

