## Active neurons a layer needed to reach a reference's KL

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

## Top-k + trained correction as published (step 4), seed 42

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

## The public dictionaries as released (step 3)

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

## Task behaviour at equal count (step 5)

Every MLP replaced at once. Mask arms keep K neurons a token on average over tokens; top-k keeps the same count at every token. Mean over the seeds with kept weights (42, 0, 1 at 64 and 128 a layer; 0 and 1 at 32 and 256). Agreement: the share of rows where the arm picks the unmodified model's answer. Logit difference kept: the mean logit difference with every MLP replaced over the unmodified model's (1 is the model's behaviour). Readings pair the seeds: ahead or behind only if so in every seed (the number of seeds in brackets).

Unmodified Qwen3-0.6B: arc_easy 0.609, hellaswag 0.478, mmlu 0.400; IOI logit difference 6.02, MCQA 3.55; second text loss 3.503 nats.

### Qwen3-0.6B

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

### Qwen3-1.7B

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

## Task behaviour at equal KL (step 5)

Each arm at the count where its test KL reaches the target (tuned top-k's three-seed test mean at 64 or 128 a layer), every measure interpolated linearly in the logarithm of the count between the two counts either side, seed by seed. Mask arms keep K neurons a token on average over tokens. A seed enters a cell only when it has kept weights at both counts either side (seed 42 only between 64 and 128). Readings pair the seeds.

### Qwen3-0.6B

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

### Qwen3-1.7B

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

## Per-token KL and agreement by the count a token received (step 5)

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

## Sparse probing of the method with the correction at 1e-4 (Qwen3-1.7B, 64 a layer)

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

## The constraint turned round: minimise the count subject to KL at or under a target (step 6)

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

