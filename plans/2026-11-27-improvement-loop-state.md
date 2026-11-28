# Improvement loop: state (updated 28 Nov 2026, 15:10 UTC)

Re-read in this order after any break: the brief with its amendments (`2026-11-27-improvement-loop.md`), this file,
`runs/INDEX.md`, the last round in the round log (`2026-11-27-improvement-loop-log.md`), `runs/SCHEMA.md`.

## Rules in force that differ from the skill's defaults

- **No approvals.** Plan a round, post one line with its planned cost, launch, write the postmortems, go on.
- **Hard cap $200 from 28 Nov 00:51 UTC**, when the account held $275.72: stop launching when credit would fall
  under **$75.72**. Check the balance before every launch; shrink a round that would pass the cap.
- Machines are destroyed as soon as their runs are verified on the laptop. A run that fails twice for the same
  reason is not tried a third time. Three families without progress does not end the loop.
- **Settings (Amendment 1, A):** 32, 64, 128, 256 neurons a layer a token (K = 896, 1,792, 3,584, 7,168); main 64;
  30% kept as one reference cell on seed 42. Done: beats the fairly tuned baseline at 64 and 128 on both models
  over three seeds (lower in every seed, 15% lower on average) and not worse on average at 32 and 256.
- **Set-up before methods (B):** no new method until B1 to B6 are done. A single-seed difference under three times
  the paired noise is "not distinguishable" (twice the spread for three-seed means).
- **Verdicts (C):** only at matched tokens, both arms' final slopes stated; "under-trained" if still improving;
  a plateau is checked at a second rate.
- **Candidates after B (D):** (1) rank by a learned per-neuron scale inside each layer, from the trained baseline,
  the multiplier kept so the split across layers is learned; (2) the learned split alone.
- Everything is chosen on validation KL at exactly K (`validation_at_k`), never on test.
- Commit and push the records after every run; no Claude or Anthropic author line.

## Now

- **Part B is closed** (log: B1 to B6, B5 final). Set-up on Qwen3-0.6B: 8 contexts an update; the correction at
  1e-4; thresholds 0.1 for the old arm; the extended token file, every context once; validation KL at exactly K
  (592 contexts); noise lines 4.3% (one seed) and 2.9% (three-seed means). No run converges even at 297,000
  contexts, so verdicts name their token count and slopes and carry the under-trained flag.
- **Where the old joint arm stands** (40,000 contexts): 64 a layer, three seeds: 12.4% below the baseline on test,
  lower in every seed (needs 15%). 128: 10.1%. 32: 14.7%. 256: 4.2%. Lead at 64 is 11% to 15% at every length.
- **Round 3** (9 candidate runs at 64 a layer, seed 42, label `ilr3`, collector `logs/collect-ilr3.log`): 4 runs
  in; 5 training until about 15:50 UTC. **Kept so far:** thresholds in the layer's cut-off at rate 0.005: 0.3581,
  16.8% below the baseline and 5.9% below the old joint arm at seed 42 (test 16.6% and 5.3%). Rate 0.002
  discarded (count falls 6.6% under K). D1 from the finished baseline: 0.376 at both rates, waiting for the
  continued baseline to compare with.
- **Round 4** (11 runs, `configs/improve-r4/`, 6 machines, label `ilr4`, collector `logs/collect-ilr4.log`,
  results only): launched 15:06 UTC from commit c9a150c; ends about 16:55. Cut-off thresholds at 64 on seeds 0
  and 1, at rate 0.01, at 128 on three seeds (+ baseline seeds 0, 1), at 32 and 256; the half-batch check.

## Waiting for a postmortem

- Round 3: `joint-layerthr`, `split-lr0.01`, `split-lr0.03`, `topk-rcorr-cont`, `split-cont-lr0.01` (training); the
  two `scaled-split-cont` runs (in, digests built, postmortems wait for `topk-rcorr-cont`).
- Round 4's 11 runs.

## Next three actions

1. Round 3's last five: digests, postmortems, verdicts, index, cross-run review, result in the log (S, V, N, F).
2. Round 4: apply the pass rule at 64 and 128 (three seeds: lower in every seed, 15% on average, on test KL at
   exactly K); 32 and 256 at seed 42; the rate 0.01; the half-batch check.
3. If it passes at 64 and 128 on Qwen3-0.6B: seeds 0 and 1 at 32 and 256, the remove-one ablation (units alone at
   the old rate; the multiplier), then Qwen3-1.7B: its token file, baseline rate grid, both arms.

## Money

- Before the cap was set: $11.32.
- Under the $200 cap (from 28 Nov 00:51 UTC, credit then $275.72; floor $75.72): $50.75 spent by 15:05 UTC
  (credit $224.97). Rounds 3 and 4 running, planned $5 and $5.50.
