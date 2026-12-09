# Postmortem: il8-cutoff-track-rcorr-fresh-b1-lr3e-05-clip10-K4608-s42

The tracked cut-off baseline on Qwen3-8B, 128 a layer, seed 42, 20,000 contexts, in the stable recipe. Rented A100
80 GB (`l8b`, vast.ai machine 64868537), commit 0909de8. **The run has no score.** It took its last training step
at 06:05:45 UTC on 9 Dec; at 06:06:43 the host restarted the container (process 1 of the container starts at that
time, the self-destruct timer was armed a second time at 06:06:45, and nothing was running after it). The run was in
its final probe; its checkpoint is written after that, so there was nothing to score. The run's own log has no error.
The machine is recorded as a bad host. Kept on the laptop: `metrics.jsonl` (all 5,000 steps), `metrics.parquet` (to
step 3,000) and the machine's logs in `logs/remote/l8b-lost/`. Cost: 3.36 hours, about $4.80.

## 1. Health (training log)

- Count 1.00 K over the last 500 steps (128 in every layer).
- No NaN. 12 of 99 windows with a spike (single batches at 3.1, 2.6 and 3.0 nats at steps 650, 850 and 1,700); no
  50-step window above 0.98 nats after step 100. 2.4% of updates after step 100 were clipped; gradient norms before
  the clip of 837 (step 1,946), 242 (step 609) and 177 (step 3,550), median 4.0.
- 2.14 hours of training (1.54 s an update with the probe).

## 2 and 3. Timeline and comparison

Training KL by 500 steps from step 500: 0.856, 0.843, 0.799, 0.752, 0.707, 0.649, 0.620, 0.598, 0.580. The
method's run in the same recipe is lower in every window (its postmortem), by 5.2% over the last 500 updates
(0.5499 against 0.5800). The same arm in the first recipe: 0.775, 0.939, 0.772, 0.722, 0.676, 0.624, 0.605, 0.588,
0.564 (through one excursion, highest 50-step mean 1.62), and 0.5505 on test.

## 4. Predictions

Not scored: the predictions were on the test KL.

## 6. Surprises

- The training KL ends 2.8% above the first recipe's run of this arm (0.5800 against 0.5644), though that run went
  through an excursion and this one did not. See the method's postmortem, surprise 1.
- A host can restart a container in the minute between a run's last step and its checkpoint. A run that saved its
  checkpoint at the last step, before the final probe, would have been recoverable.

## 7. Verdict

**No result.** Not run again: the credit allowed one more Qwen3-8B run, and it went to the method on seed 0 at 64
a layer (`il8-joint-cut-track-bw0.5-thr0.005-fresh-b1-corr3e-05-clip10-K2304-s0`). The cluster's plan runs this
cell.
