# Dead latents and the warm start's lead: step 1, from stage 4's logs

Plan: `plans/archive/2026-11-16-dead-latents-and-the-warm-start-lead.md`. This is an interim note: no run of the plan has
been made. Tables are from `python scripts/tables.py dead-logs`.

## Outcome so far

No rule of the plan can be read yet. Three things are already in stage 4's logs:

1. **At k = 16, BatchTopK's 15% are not dead by the loss's definition.** 15.0% of its latents never fire on the 1M
   evaluation tokens, but only 0.3% were silent for 10M tokens at the end of training, and never more than 4.6% in
   any run at any logged step. The auxiliary loss, which acts only on latents silent for 10M tokens, never saw most
   of them. Whether they are rare or fire only under the training gate needs a checkpoint.
2. **At k = 256 they are dead.** 8.6% were silent for 10M tokens at the end of training, against 2.3% for the warm
   start. The two arms are level until about step 7,500 (the hand-over is at 3,750); BatchTopK's share then rises
   to 9% by step 25,000 and stays there, while the warm start's settles near 2%. The global threshold follows
   BatchTopK at both budgets.
3. **The auxiliary loss explained none of the residual in any arm.** Its unweighted error is the dead latents'
   reconstruction error as a share of the residual's variance; 1 means no better than nothing. Over every logged
   step with a dead latent it averaged 1.004 to 1.005 for BatchTopK and never went below 1.0015. This bears on step
   2: if dead latents get no gradient from the loss, its coefficient is a dead knob and only the window can matter.
   The logs cannot say why. New runs log the share of dead latents with a positive pre-activation in the batch
   (`aux_reached`), which is the share the loss can reach.

## Not run, and caveats

- Stage 4's checkpoints were not kept. The count on 10M held-out tokens (read 1) and the thresholds against
  firing rates (read 3) are read from the plan's own runs, as the plan allows.
- k = 256 has two seeds per arm until the third is run.
- Point 3 is a reading of a logged scalar, not a check of the gradient. It has not been verified.

## Tables

Dead latents three ways (mean over seeds; the held-out count needs a checkpoint)

| Arm | k | Seeds | Never fire on the 1M evaluation tokens | Never fire on 10M held-out tokens | Silent for 10M tokens at the end of training | Most silent at any logged step |
|---|---|---|---|---|---|---|
| BatchTopK | 16 | 3 | 15.0% | not read | 0.3% | 3.8% |
| gthr-v2 | 16 | 3 | 14.9% | not read | 0.3% | 4.2% |
| warm-10+bw-0.03 | 16 | 3 | 5.3% | not read | 0.1% | 3.5% |
| BatchTopK | 256 | 2 | 11.1% | not read | 8.6% | 9.8% |
| gthr-v2 | 256 | 2 | 11.9% | not read | 9.5% | 10.4% |
| warm-10+bw-0.03 | 256 | 2 | 2.8% | not read | 2.3% | 2.5% |

Share of latents silent for 10M tokens, over training (the hand-over from BatchTopK's selection is at step 3,750)

| k | Arm | Seed | 3,750 | 5,000 | 7,500 | 10,000 | 15,000 | 20,000 | 25,000 | 30,000 | 37,499 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 16 | BatchTopK | 42 | 0.9% | 1.2% | 4.1% | 1.7% | 2.3% | 2.3% | 1.3% | 0.7% | 0.3% |
| 16 | BatchTopK | 0 | 0.9% | 1.5% | 1.0% | 3.0% | 1.7% | 2.0% | 1.2% | 0.6% | 0.2% |
| 16 | BatchTopK | 1 | 0.8% | 1.8% | 2.6% | 2.1% | 2.6% | 2.2% | 1.4% | 0.7% | 0.3% |
| 16 | gthr-v2 | 42 | 0.9% | 1.2% | 4.1% | 2.0% | 2.3% | 2.3% | 1.4% | 0.7% | 0.3% |
| 16 | gthr-v2 | 0 | 0.9% | 1.6% | 1.2% | 3.5% | 1.8% | 1.9% | 1.3% | 0.6% | 0.2% |
| 16 | gthr-v2 | 1 | 0.8% | 1.8% | 2.7% | 2.2% | 1.4% | 2.1% | 1.3% | 0.6% | 0.3% |
| 16 | warm-10+bw-0.03 | 42 | 0.9% | 1.4% | 1.5% | 1.0% | 0.7% | 0.5% | 0.2% | 0.2% | 0.0% |
| 16 | warm-10+bw-0.03 | 0 | 0.9% | 1.4% | 1.8% | 1.1% | 0.7% | 0.4% | 0.2% | 0.1% | 0.0% |
| 16 | warm-10+bw-0.03 | 1 | 0.8% | 2.0% | 1.7% | 1.4% | 0.6% | 0.4% | 0.2% | 0.1% | 0.1% |
| 256 | BatchTopK | 42 | 0.8% | 1.1% | 1.1% | 1.8% | 3.9% | 8.4% | 9.1% | 9.6% | 8.9% |
| 256 | BatchTopK | 0 | 0.9% | 1.1% | 0.9% | 2.0% | 4.2% | 7.6% | 9.4% | 8.9% | 8.3% |
| 256 | gthr-v2 | 42 | 0.8% | 1.2% | 1.2% | 1.9% | 4.2% | 9.2% | 10.1% | 10.3% | 9.6% |
| 256 | gthr-v2 | 0 | 0.9% | 1.2% | 1.1% | 2.1% | 4.7% | 8.5% | 10.2% | 9.9% | 9.3% |
| 256 | warm-10+bw-0.03 | 42 | 0.8% | 0.8% | 1.6% | 1.1% | 1.2% | 2.0% | 2.6% | 2.5% | 2.4% |
| 256 | warm-10+bw-0.03 | 0 | 0.9% | 0.7% | 1.0% | 1.2% | 1.1% | 1.8% | 2.2% | 2.3% | 2.2% |

The auxiliary loss's unweighted error (the dead latents' reconstruction of the residual, as a share of the residual's variance; 1 is no better than nothing), over the logged steps on which a latent was dead

| Arm | k | Runs | Lowest | Mean | Highest |
|---|---|---|---|---|---|
| BatchTopK | 16 | 3 | 1.0016 | 1.0043 | 1.0220 |
| gthr-v2 | 16 | 3 | 1.0015 | 1.0043 | 1.0228 |
| warm-10+bw-0.03 | 16 | 3 | 0.9798 | 0.9958 | 1.0221 |
| BatchTopK | 256 | 2 | 1.0015 | 1.0051 | 1.0452 |
| gthr-v2 | 256 | 2 | 1.0015 | 1.0052 | 1.0401 |
| warm-10+bw-0.03 | 256 | 2 | 1.0012 | 1.0047 | 1.0382 |
