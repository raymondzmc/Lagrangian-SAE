# Dead latents and the warm start's lead: the plan

Received from the lead author on 2026-11-16 and committed before any run it governs. The plan as received follows
the readings below. Pass rules are not edited after results; a change to this file is its own commit, made before
the results it governs are looked at, and named in the report.

## Readings fixed before any run

The plan leaves these open. They were fixed on 2026-11-16, before any run, and the lead author can veto any of them.

1. **Dead rate in the rules** is the share of latents that never fire on the 1M evaluation tokens at the matched
   count, averaged over seeds. It is the column the 11% to 15% came from. The other two counts of step 1 are
   reported beside it and decide nothing.
2. **Which budget decides.** The outcome table is read at k = 256, the only budget that can pass a margin. The same
   numbers are reported at k = 16, for the mechanism.
3. **Selection.** A pilot's score is its explained variance on all 1,000 validation contexts at the matched count
   (the gate's scale solved on the first 400 of them, as in every run of the last plan).
4. **Best against best.** Each arm has two settings at each budget, T1's and the tuned one, on three seeds each.
   An arm's best is the setting with the higher mean count-matched explained variance over the three seeds on the
   test rows. The same comparison is also reported tuned against tuned and T1's against T1's.
5. **A lead that falls under both margins** is one that is not past a margin in all three seeds.
6. **Dead rate under half its current value** is read on seed 0: no pilot's dead rate is below half that of
   stage 4's BatchTopK run on seed 0 at the same budget.
7. **Read 3 shows the mechanism** if the rank correlation between a latent's threshold and its firing rate, over
   latents that fire on the held-out tokens, is above +0.2 in every warm-start run at the budget.
8. **The largest held-out set** is the first 9,800 contexts of the 70,000 drawn after the training file
   (10.0M tokens with the first position dropped). No run has seen them.
9. **Stage 4's checkpoints were not kept**, so reads 1 and 3 need new runs, as the plan allows. The training logs
   were kept: read 2 and the third count of read 1 come from them.
10. **Names.** A run under T1's auxiliary setting keeps its stage 4 name (`s4-<arm>-k<k>-s<seed>`). A run under
    another setting is `dl-<arm>+w<window>M+c<1/coefficient>-k<k>-s<seed>`.

## The plan as received

This plan settles the question in about a day and $15 to $20, with the rules fixed before any run. The cost is above the $5 I quoted, because tuning the baseline fairly takes pilots and the warm start has to be run under the tuned setting too.

**Question:** at k = 16 and 256 on GPT-2 small, does the warm start's lead survive once BatchTopK has as many working latents?

### Step 1: reads on stage 4's checkpoints and logs (no training)

1. **Three dead counts per arm:** never fired on the 1M evaluation tokens (the current column), never fired on the largest held-out set available (10M tokens if it exists), and silent for 10M tokens at the end of training (the loss's own definition). This shows whether BatchTopK's 11% to 15% are dead or just rare, and whether the loss ever acted on them.
2. **Dead share over training, per arm, same seed.** The two arms share their first 10% of steps. If the curves split after the hand-over, the logs show whether BatchTopK keeps losing latents or the warm start revives them.
3. **Threshold against firing rate in the warm start.** Rare latents sitting at lower thresholds would be the mechanism.

If the checkpoints are gone, reads 1 and 3 move into step 3's runs.

### Step 2: tune BatchTopK's auxiliary loss (8 pilot runs)

- **Grid:** dead window 2M or 0.5M tokens, coefficient 1/32 or 1/8, top-512 unchanged. That is four settings at k = 16 and 256, seed 0.
- **Selection:** the setting with BatchTopK's best count-matched explained variance on validation rows, chosen per budget. The baseline gets its best case.

### Step 3: the comparison (12 runs)

| Arm | Auxiliary setting | Runs |
|---|---|---|
| BatchTopK | tuned | 4 (seeds 42 and 1 at both budgets; seed 0 comes from the pilot) |
| Warm start | tuned, same setting | 6 (three seeds at both budgets) |
| BatchTopK and warm start | T1's setting, k = 256 | 2 (the missing third seed) |

The warm start runs under the tuned setting too, so the test does not trade an untuned baseline for an untuned method. Scoring is count-matched as before, and the comparison is best against best.

### Rules, fixed now

Margins stay as in your plan: 0.005 of explained variance, 5% of loss increase, every seed. Only k = 256 can pass a margin, because the k = 16 lead is already under both; k = 16 is there for the dead-latent mechanism.

| Outcome | Reading | Next |
|---|---|---|
| BatchTopK's dead rate comes within 2 points of the warm start's, and the lead falls under both margins | The lead was an untuned baseline | Close contribution 2 and report per-latent thresholds as a tie worth about 0.001 |
| Dead rate matches, and the lead at k = 256 is past a margin in all three seeds | Per-latent thresholds help at high L0 for their own reason | Run k = 512 and one more model before claiming it |
| No setting brings BatchTopK's dead rate under half its current value, the lead holds, and read 3 shows the mechanism | Per-latent thresholds keep latents alive that the auxiliary loss cannot | Write it as a section: fewer dead latents without tuning |
| Anything else | Unresolved | Report as is; no claim |
