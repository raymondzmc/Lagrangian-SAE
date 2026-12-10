# Fixed-KL and task behaviour: log

## Step 1. Checkpoints (3 Dec, no spend)

- Our arms: `model.name` in every `configs/improve-*` file is `Qwen/Qwen3-0.6B` or `Qwen/Qwen3-1.7B`, the
  post-trained (chat) checkpoints, not `-Base`.
- Transcoders: `mwhanna/qwen3-0.6b-transcoders-lowl0` and `mwhanna/qwen3-1.7b-transcoders-lowl0`; their
  `config.yaml` names `Qwen/Qwen3-0.6B` and `Qwen/Qwen3-1.7B`, input hook `mlp.hook_in` (the MLP's input after its
  norm), output hook `mlp.hook_out`. Per layer 163,840 features, `W_enc`, `W_dec`, `b_enc`, `b_dec` in bfloat16, no
  threshold and no skip matrix, so circuit-tracer's loader applies a ReLU. Same checkpoint as our arms.
- SAEs: Qwen-Scope (arXiv 2605.11887) for Qwen3-1.7B are `Qwen/SAE-Res-Qwen3-1.7B-Base-W32K-L0_50` and `..._L0_100`:
  top-k SAEs (k = 50 and 100) of width 32,768 on the residual stream after each decoder layer, trained on
  `Qwen/Qwen3-1.7B-Base`. A different checkpoint: they are run on Base, with KL and loss measured against Base, and
  labelled "across checkpoints". No arm is trained on Base.

## Step 2. Fixed-KL table from existing runs (3 Dec, no GPU)

`scripts/fixedkl_tables.py` (tables in `2026-12-03-fixed-kl-and-task-behaviour-tables.md`). Linear in KL against the
logarithm of the count, as the brief says (the report's earlier "count needed for a fixed KL" table used log KL;
the two differ by under one neuron a layer at these targets). Targets: tuned top-k's three-seed test mean at 64 and
128 a layer. The method needs 38 (37 to 40 over seeds) and 85 (81 to 91) a layer on Qwen3-0.6B, 43 (43 to 43) and
92 (90 to 95) on Qwen3-1.7B: 0.60, 0.66, 0.67 and 0.72 times top-k's count. The lead author's 39, 85, 43, 92 are
confirmed (39 is 38.5). The tracked cut-off needs 53, 106, 55, 109. Targets from steps 3 and 4 to be added.

## Full-size checks and step 3 (3 Dec, 19:56 to 21:05 UTC)

- `fkc` (RTX 4090, $0.30): 100 steps of the published recipe on each model (`configs/fixedkl-check/`): it trains and fits
  (Qwen3-1.7B at 23.5 GB of 24); KL falls from 2.87 to 0.91 on Qwen3-0.6B within the warm-up while the reconstruction
  term stays near 0.33 and the KL weight rises from 0.12 to 0.36. Behaviour --quick passed on one checkpoint of each
  model; the full measure of one Qwen3-0.6B arm takes 3 minutes (the method at 64 a layer, seed 42: KL 0.357 as its
  scoring, ARC-Easy agreement 0.71, IOI logit difference kept 0.92, MCQA 0.26).
- Unmodified models (full rows): Qwen3-0.6B ARC-Easy 0.609, HellaSwag 0.478, MMLU 0.400; Qwen3-1.7B 0.675, 0.475, 0.425
  on the quick rows (full rows with the behaviour set). Every benchmark is at least 10 points above chance (0.25):
  none is dropped.
- `fkt` (A100 80 GB, about $1.70 plus downloads; host chosen for its lower download price): step 3 done. Transcoders
  with every MLP replaced and no error term: Qwen3-0.6B KL 8.60, loss increase 8.26, top-1 agreement 0.022, 44.6 active
  features a layer; Qwen3-1.7B KL 11.70, 11.65, 0.031, 20.4 a layer (the paper lists L0 19 for the 1.7B set: the ReLU
  circuit-tracer applies reproduces it). Benchmarks at chance. Mean single-layer FVU 0.583 and 0.511.
  Diagnostic (`scripts/transcoder_single_layer.py`, same machine, weights cached): KL with one layer replaced, mean over
  layers, Qwen3-0.6B 0.524 (layers 0, 1, 2: 2.94, 1.20, 4.13; the other 25 sum to 6.40); Qwen3-1.7B 0.630 (layers 0, 1, 2: 3.36, 4.31, 4.64; the other 25 sum to 5.35). Layers 0 and 2 have FVU near or above 1. Possible cause not tested:
  our rows have no leading special token. Even without layers 0 to 2 the single-layer KLs sum to 5.4 to 6.4 nats (corrected 4 Dec: first written as 10 to
  13, which left out only the worst layer), so the conclusion (no count of ours is near; "outside the counts run") does not depend on it.
- Qwen-Scope SAEs on Qwen3-1.7B-Base, one site, across checkpoints: k = 50: KL 1.57, 1.07, 0.28 at layers 7, 14, 21;
  k = 100: 1.40, 0.97, 0.18.
- Mistakes: the contact check expected an RTX 4090 by name (fixed in `fleet.py`); two collectors watched `fkt` for a
  while and I killed the older; a restarted collector lacked the API key and was restarted with it.

## Launches (3 Dec, 20:14 to 21:57 UTC)

Step 4 (`fkp06a`, `fkp06b`, `fkp17a`, `fkp17b`, `fkp06l`), the top-k repeats (`fkr06a`, `fkr06b`), the probing repeat
(`fkpr`); then the behaviour set (`fkb06`, `fkb17a`-`c`, checkpoints sent from the laptop at 5 to 7 MB/s). `fkp06b`'s
first machine downloaded at 53 Mb/s and was replaced (host excluded). `fkb17c`'s send passed the launcher's 30-minute
limit at 8 GB; the two missing run folders were sent by hand and its job started by hand at 21:57.

## Step 4 on Qwen3-0.6B, repeats, behaviour of Qwen3-0.6B (3 Dec, 22:00 to 22:20 UTC)

- Published bypass form: 64 a layer validation 0.4277 (tuned 0.4304, -0.6%), test 0.4267; 128 a layer 0.3404 (tuned
  0.3339, +1.9%), test 0.3373. Without the bypass: 0.4970 (+15.5%) and 0.3663 (+9.7%). Both published runs lead the
  tuned baseline through the middle of training and are caught as the tuned rate decays (postmortems). Readings: at
  64 a layer the comparator is the published bypass form, inside the one-seed noise line (4.3%), so no seeds 0 and 1
  and the pass-rule table stays as it is; at 128 the tuned baseline stays the comparator.
- The four top-k repeats (32 and 256 a layer, seeds 0 and 1) reproduce their first runs to every stored digit.
- Behaviour of all Qwen3-0.6B arms is in (`fkb06`, `fkr06a`, `fkr06b`, `fkp06a`, `fkp06b`). The unmodified Qwen3-1.7B
  (full rows): ARC-Easy 0.723, HellaSwag 0.613, MMLU 0.547.
- Step 6 started at 22:24 on Qwen3-0.6B while Qwen3-1.7B's behaviour finishes: its inputs (step 2, the 0.6B behaviour,
  the comparator's validation KL) are in, and step 5's money is already committed.

## Step 4 done; step 5 done; step 6 attempt 1 (3 Dec, 22:30 to 23:45 UTC)

- Step 4 complete. Qwen3-1.7B, validation at K: 64 a layer tuned 0.5480, published without the bypass 0.5910 (+7.9%),
  with it 0.6029 (+10.0%); 128 a layer tuned 0.4049, 0.4524 (+11.7%) and 0.4926 (+21.7%). 160,000 contexts, Qwen3-0.6B,
  64 a layer: the published bypass form 0.3831 against tuned 0.3510 (+9.1%), flat at the end. Reading: the comparator is
  tuned top-k everywhere except Qwen3-0.6B at 64 a layer (the published bypass form, -0.6%, inside the noise line). No
  published version is lower by more than the noise line anywhere: no seeds 0 and 1, the pass-rule table stands.
  In every published run the recipe leads in the middle of training, or stalls (1.7B, 128), and is caught as the tuned
  baseline's rate decays; it has no decay.
- Step 5: all behaviour files are in (60 kept checkpoints, the eight published runs, the four repeats, both
  transcoder sets, both unmodified models). Probing repeat: the method with the correction at 1e-4 on Qwen3-1.7B at
  64 a layer (seed 42) reproduces exactly (test KL 0.4918) and probes 0.6716, 0.7506, 0.8102 at k = 1, 5, 16, above
  top-k's seed 42 (0.6547, 0.7433, 0.8074) and the 3e-5 method's (0.6515, 0.7303, 0.8037).
- Step 6, attempt 1 passes: validation KL 0.4258 (target 0.4277, -0.4%) at 41.5 a layer (step 2: 39.5, +5%). Attempt 2
  (a ceiling at the starting count), launched in parallel, was stopped unfinished. Follow-ups launched as the brief
  says: the 128 target and seeds 0 and 1 on Qwen3-0.6B (`fkq3`-`fkq5`), then Qwen3-1.7B at both targets (`fkq6`,
  `fkq7`; targets 0.5480 and 0.4049, step 2's counts 46.0 and 94.5 a layer).
- Deadline of `fkpr` extended by 45 minutes on the machine (its sleeper replaced) so its probing could finish.

## Step 6 complete; deliverable (4 Dec, 00:50 to 01:40 UTC)

- Qwen3-0.6B, seeds 0 and 1: the 64 target passes on both (0.4315 at 43.2 a layer; 0.4227 at 42.4); the 128 target
  misses narrowly on both (seed 0 KL +2.2% at 91.1 a layer; seed 1 KL -2.5% at 95.6, count +15%). Qwen3-1.7B, seed 42:
  both targets pass (0.5471 at 45.2 a layer against 0.5480 and 46.0; 0.4085 at 89.1 against 0.4049 and 94.5). In all,
  7 of 9 runs pass with attempt 1's controller unchanged. Seeds 0 and 1 on Qwen3-1.7B not run (the brief's order puts
  Qwen3-1.7B last; read as seed 42).
- Deliverable: a section "Fixed-KL comparison and task behaviour" in the report, its tables generated by
  `scripts/fixedkl_tables.py` between markers; the one-page summary in `2026-12-03-fixed-kl-summary.md`.
- Correction: the transcoders' single-layer KLs over layers 3 to 27 sum to 6.4 (Qwen3-0.6B) and 5.4 nats (Qwen3-1.7B),
  not 10 to 13 as first written above.
- Total spend $18.96 of the $40 cap (account balance $52.45 to $33.49). Nothing is running; the account lists no
  instance.

## Open items run (4 Dec, 01:28 to 03:45 UTC); a fetch deleted the first transcoder files

- Run: the method at 1e-4 on Qwen3-1.7B at 64 a layer, seeds 0 and 1, probed; step 6 on Qwen3-1.7B, seeds 0 and 1 at
  both targets; the transcoders with <|endoftext|> before every context (behaviour and single-layer). All files back.
- **Mistake: data lost and rerun.** `merge_runs.sh` treats a folder without `final.json` as an unfinished training
  run and replaces everything in it but the hand-written files. The BOS evaluation wrote into the same folders as the
  first transcoder evaluation, so its fetch deleted `behaviour.json`, `quick-behaviour.json` and `single-layer.json`
  of both transcoder sets (their numbers survive in the committed tables, report and this log). Fixed: a folder with
  no `final.json` and no `metrics.jsonl` on either side now only gains files (test added). The first evaluation is
  run again so that the tables stay generated from `runs/`.

## Open items: results (4 Dec, 04:00 to 05:10 UTC)

- The method at 1e-4 on Qwen3-1.7B at 64 a layer, seeds 0 and 1: test KL 0.5029 and 0.5046 (seed 42 0.4918); probing
  k = 1, 5, 16: 0.6606, 0.7473, 0.8050 and 0.6626, 0.7490, 0.8075. Over three seeds: above the 3e-5 method in every
  seed at every k; above top-k in every seed at k = 1 and 5 (k = 5 margins +0.0073, +0.0040, +0.0003), level at 16;
  level against the cut-off at 5 and 16.
- Step 6 on Qwen3-1.7B, seeds 0 and 1: 64 target seed 0 passes (0.5464 at 46.8 a layer), seed 1 misses on KL (-2.4%);
  128 target seed 0 misses on KL (+2.1%), seed 1 passes (0.3990 at 93.1). Over all twelve runs 8 pass; 11 of 12 land
  within 10% of step 2's count.
- Transcoders with <|endoftext|> before every context: KL 8.86 (Qwen3-0.6B) and 12.23 (Qwen3-1.7B), against 8.60 and
  11.70 without; layer 0's FVU worse. The missing leading token is not the cause.
- The first transcoder evaluation, run again after the fetch deleted it (`fkxr`): every printed number reproduces.
- Report section, summary, tables, caveats and cost updated. Total $27.13 of the $40 cap. Nothing is running; the
  account lists no instance.

## Step 4 on three seeds (4 Dec, 05:10 to 07:05 UTC)

- Seeds 0 and 1 of the published recipe in its better form at each setting (the bypass form on Qwen3-0.6B, the form
  without it on Qwen3-1.7B), each with its behaviour. Validation KL against tuned top-k, three-seed mean: Qwen3-0.6B
  64 a layer -1.0% (-0.6, -1.0, -1.4: lower in every seed, inside the 2.9% line), 128 +2.0%; Qwen3-1.7B 64 +4.8%, 128
  +10.7% (beyond the 9.4% line: tuned stronger). No setting where the published recipe is lower by more than the
  noise line, so the pass-rule table stands; against the published bypass form at 64 a layer on Qwen3-0.6B the method
  is 15.1% lower on test (16.3, 12.7, 16.3: still "beats").
- One machine downloaded at 27 Mb/s and was replaced (host excluded). Postmortems first judged the Qwen3-1.7B seeds
  against Qwen3-0.6B's one-seed line by mistake; corrected to 14%.
- Total $31.94 of the $40 cap. Nothing is running.

## Proposed, not approved, not scheduled (9 Dec)

Asked whether existing SAE methods had been tried directly on neurons, I listed four variants that were never run:
selection trained on reconstruction only, BatchTopK exactly as published, an L1 penalty, and a Gated-SAE gate. They
are my proposals, not part of this brief or of any other; the lead author has not approved them, and nothing is
launched or queued. Every experiment that was asked for is finished. The existing evidence and the argument for why
SAE methods do not transfer trivially were given in conversation; they are not yet written into the report.
