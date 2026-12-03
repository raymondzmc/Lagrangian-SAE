## Active neurons a layer needed to reach a reference's KL

Test KL. Mask arms keep K neurons a token on average over tokens; top-k keeps the same count at every token. Each cell is the count at which the arm's three-seed mean curve reaches the target, interpolated linearly in KL against the logarithm of the count between the counts run (32, 64, 128, 256 a layer); in brackets the range over the three seeds, each seed's own curve interpolated the same way. "Outside the counts run" is not extrapolated.

| Model | Reference | Target KL | Top-k + trained correction (tuned; same count at every token) | Tracked cut-off + trained correction | The method | The method against tuned top-k |
|---|---|---|---|---|---|---|
| Qwen3-0.6B | Tuned top-k + trained correction at 64 a layer | 0.4310 | 64 (63 to 65) | 53 (52 to 55) | 38 (37 to 40) | 0.60 times the count |
| Qwen3-0.6B | Tuned top-k + trained correction at 128 a layer | 0.3317 | 128 (125 to 133) | 106 (105 to 107) | 85 (81 to 91) | 0.66 times the count |
| Qwen3-1.7B | Tuned top-k + trained correction at 64 a layer | 0.5632 | 64 (60 to 67) | 55 (52 to 58) | 43 (43 to 43) | 0.67 times the count |
| Qwen3-1.7B | Tuned top-k + trained correction at 128 a layer | 0.4093 | 128 (126 to 134) | 109 (107 to 111) | 92 (90 to 95) | 0.72 times the count |

The three-seed test means the curves are made from:

| Model | Arm | 32 a layer | 64 a layer | 128 a layer | 256 a layer |
|---|---|---|---|---|---|
| Qwen3-0.6B | Top-k + trained correction (tuned; same count at every token) | 0.5455 | 0.4310 | 0.3317 | 0.2539 |
| Qwen3-0.6B | Tracked cut-off + trained correction | 0.5135 | 0.4012 | 0.3060 | 0.2345 |
| Qwen3-0.6B | The method | 0.4557 | 0.3632 | 0.2856 | 0.2252 |
| Qwen3-1.7B | Top-k + trained correction (tuned; same count at every token) | 0.7188 | 0.5632 | 0.4093 | 0.2956 |
| Qwen3-1.7B | Tracked cut-off + trained correction | 0.6779 | 0.5331 | 0.3727 | 0.2664 |
| Qwen3-1.7B | The method | 0.6326 | 0.4707 | 0.3537 | 0.2600 |

