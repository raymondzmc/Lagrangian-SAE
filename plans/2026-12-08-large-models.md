# Qwen3-8B and Qwen3-14B in the paper: what $50 can settle before the cluster (8 Dec 2026)

Asked by the lead author on 8 Dec: "I want the paper to have Qwen3-8B and also 14B. There are $50 of credits left,
ensure our method is the best for both 8B and 14B. I will ask my co-author for the cluster after."
State: `2026-12-08-large-models-state.md`. Rules of the improvement loop apply.

## What this can and cannot do

The three-seed tables for both models will come from the cluster. $50 buys about four full-length runs on these
models, so it cannot produce those tables or a tuning grid. What it can do is find out, before cluster time is
spent, whether the method as it now stands (cut-off tracked, 7 Dec) wins on each model on one seed, and remove what
would stop the cluster's runs (Qwen3-14B did not fit an 80 GB card on 29 Nov).

"Ensure the method is the best" is read as: give the method every fair chance and check the outcome early. It is not
read as licence to choose on test data, to tune the method and not the baselines, or to report only what favours
it. If a pilot shows the method is not the best on a model, that is reported as it is, with what was tried.

**"Best" on a model and count** (the reading the paper's table will use): the method's test KL at exactly K below
top-k + correction and below the tracked cut-off + correction, on the mean of three seeds. In the pilots, one seed:
below the tracked cut-off on seed 42. Top-k is not run in the pilots unless money is left, because the tracked
cut-off was 4.5% to 8.1% below top-k on Qwen3-8B in every seed and at every count; that this holds on Qwen3-14B is
an assumption until the cluster runs top-k.

## Where each model stands

- **Qwen3-8B** (seed 42, 7 to 8 Dec): the tracked form is 11.6% and 12.7% below top-k and 7.1% and 2.5% below the
  tracked cut-off at 64 and 128 a layer. Open: the other two seeds; the seed that collapsed without tracking; the
  64 run's scoring at exactly K. All three go to the cluster (the tracked form's six runs at 64 and 128; the
  baselines are there already).
- **Qwen3-14B**: nothing has run. It ran out of memory at the first update on an 80 GB card with the frozen model in
  half precision and one context a batch.

## Why Qwen3-14B did not fit, and the change (no run needed to find it)

The correction on Qwen3-14B is 2.10 billion numbers, 8.4 GB in single precision. At the first update Adam
allocates its two moments (16.8 GB) and its default step makes a temporary of the parameters' size (8.4 GB); the
probe holds one copy of every parameter from step 0 (8.4 GB) and makes another at every point it reads (8.4 GB), and
twice a gradient copy at deep points. Beside the model (29.6 GB in half precision), the parameters and their
gradients (16.8 GB) and one context's activations, that is over 80 GB.

Two settings, for every arm on Qwen3-14B (`improve.large_configs`), neither of which changes what is trained:

- `optim.fused: true`: Adam's fused step, in place, no temporary (differs from the default step in rounding only; a
  test holds the two to 0.1% on a tiny run).
- `log.probe.lean: true`: the probe keeps and makes no copy of the correction. Left out: the correction's
  update-to-weight ratio and the half-batch gradient reads. A test holds every other number to the full probe's.

Expected peak: 29.6 + 4 x 8.4 + about 9 of activations = about 72 GB. To be measured.

Also for Qwen3-14B only: the method's averaged thresholds are not kept (their scoring is a second scale solve and a
second pass over the test rows that no table reads; 40 minutes a run on the cluster).

One thing found on the way: the full probe's half-batch gradient passes are training-mode passes, so in a run with a
tracked cut-off they move the cut-off a little at each of the 14 deep points (28 extra tracking steps on the probe
batch, which is held out and is not test data, among 10,000 to 20,000). The tracked baseline and the tracked form on
Qwen3-0.6B, 1.7B and 8B all have it; the lean probe does not. Not corrected in those runs, so that further Qwen3-8B
seeds match the ones there are.

## Settings on the large models

The cluster's, unchanged: the correction at 3e-5 for every arm (not tuned on either model), 20,000 contexts, 5,000
updates of 4 contexts (Qwen3-14B: four batches of one context), the method's thresholds at 0.005, kernel 0.5, the
same multiplier, `track_cut: 0.05` for the method and for the cut-off baseline. Nothing is tuned here; there is no
money for a grid that every arm would have to be given.

Known risk: at 3e-5 every arm on Qwen3-8B has spikes in 13 to 26 of 139 windows (top-k at 128 a layer, seed 42, went
to 3.9 nats between steps 500 and 1,000 and came back). Qwen3-14B's matrices are wider, so the same rate is a larger
step. If an arm diverges there (window mean above 2 nats after step 1,500), both arms are stopped and the pair is
run again at 2e-5, the rate that keeps rate x width at Qwen3-8B's value; that would be said in the report.

## Runs, in order (each launch announced with its cost)

1. **Fit and timing** on one A100 80 GB: the check config (30 updates, a small scoring) of the method at 128 a
   layer. Read: peak memory, seconds an update. If it fits, the same machine goes straight on to run 2.
2. **Qwen3-14B at 128 a layer, seed 42**: the method and the tracked cut-off, full length. 128 first because it is
   where the method's margin over the cut-off is thinnest on every model so far; a win there makes a win at 64
   likely (the gain at 64 has been at least the gain at 128 on all three models).
3. **Qwen3-14B at 64 a layer, seed 42**: the same pair, if the money covers it after run 2's cost is known.
4. With what is left: top-k at one count on Qwen3-14B.

Hypotheses and predictions are in each run's `hypothesis.md` before it starts.

## Hand-over to the cluster (written at the end)

The configs for both models (`configs/large/`), one command for the co-author, and what the pilots showed.

## Money

Credit $50.69. A full-length Qwen3-14B run is estimated at $10 to $12 (A100 80 GB at $1.13 to $1.25 an hour today,
about 9.5 hours with scoring); to be corrected by run 1's timing. Deadlines are sized from start-to-`final.json`
wall-clock times 1.25, not from training time. The credit is not to go under $4.
