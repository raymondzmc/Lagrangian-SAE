# Fixed-KL comparison and task behaviour: summary (3 Dec 2026)

The full section, with every table, is in [2026-11-27-improvement-loop-report.md](2026-11-27-improvement-loop-report.md) ("Fixed-KL comparison and task behaviour"). Mask arms keep K neurons a token on average over tokens.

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
