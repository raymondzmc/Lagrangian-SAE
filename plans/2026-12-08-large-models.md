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

## The fit check (8 Dec, 23:08 to 23:31 UTC, one A100 80 GB)

The first check still ran out of memory, at the second update's backward pass (75.8 GiB allocated, 3.91 GiB asked
for). The traceback gave the third cause: the forward pass takes each layer's matrix as `parameter[layer]` of a
stack of 40, and autograd's route for that makes, at every layer of the backward pass, a zero tensor the size of
the whole stack (3.91 GiB) and sums those into a total it holds beside `.grad` until the pass ends. With four
batches to an update that is 11.7 GiB over the gradients themselves, and 80 tensors of 3.9 GiB written and added
per pass.

Third setting, for every arm on Qwen3-14B: `trainable.slice_gradients: true` (`mask._SliceGradient`): each layer's
gradient of the two stacked matrices is added straight into the parameter's `.grad`. Tests hold the gradients to
autograd's own (one batch and two summed) and a tiny run to the same result.

Second check, with it: **peak 69.2 GiB** of 79.4, **2.17 seconds an update** (Qwen3-8B on the same kind of card:
4.9), count 1.0 to 1.5 K over the first 30 updates and falling. A full run is then about 3.0 hours of training and
about 4.3 hours start to `final.json`: about $5.50 at $1.23 to $1.29 an hour, not $10 to $12.

## Runs after the check (replaces the list below, which was written before it)

With a run at $5.50 the money covers the whole seed-42 table on Qwen3-14B: the method, the tracked cut-off and top-k
at 64 and 128 a layer (six runs, about $33). The method and the cut-off at 128 go first; the other four start when
the method's run has passed step 800 without diverging. What is left after the six is decided then, between a
second seed of the thinnest comparison on Qwen3-14B and the seed that collapsed on Qwen3-8B.

## 3e-5 is too large a step on Qwen3-14B (9 Dec, 00:40 UTC): every arm goes to 2e-5

The method's first run at 128 a layer and 3e-5 (`il14-joint-cut-track-…-corr3e-05-K5120-s42`) trained normally to step
580 (training KL 0.9 nats), then in 20 updates went to 4.7 and stayed between 4.9 and 5.5 nats for 200 updates
(gradient norm 26 to 37 at the jump, 6 before), coming back to 1.3 by step 880. Through all of it the count stayed
within 10% of K, the multiplier under 0.8 and the mean threshold at 1.01 to 1.03: this is the correction's step, not
the count's control. It is the event the plan's "known risk" named, earlier and larger than the trigger written
there (a window mean above 2 nats after step 1,500), so the rule was applied at step 900 and not waited for: the
run was stopped (its log is kept, 964 steps) and the method was started again at 2e-5 on the same machine. Every arm
on this model takes 2e-5 (`improve.LARGE_RATE`); nothing else changes. Whether 2e-5 is stable is itself checked at
step 900 of the first run before the other four are launched.

The tracked cut-off's run at 3e-5 was left to pass the same steps first, to see whether the event is the arm's or
the rate's; what it showed is in the round log.

## 2e-5 broke too; the cause is an unclipped Adam step, and every arm takes a clip (9 Dec, 02:10 UTC)

The method at 2e-5 trained better than at 3e-5 to step 800 (0.67 to 0.75 nats) and then broke harder: step 807 at
8.4 nats after one update with a gradient norm of 422, step 841 at 19.3 nats after one of 631, then 5.6 nats to step
1,050, not recovering. The median gradient norm of an update is 4.9. So the rate was not the cause; it moved the
event.

What the logs of every model show, once looked for: about one update in a thousand has a gradient 20 to 200 times
the median. On Qwen3-0.6B and 1.7B nothing follows. On Qwen3-8B the one top-k run that went to 3.9 nats had 331 and
712 just before, and the seed that collapsed without tracking had 658 and 1,803 just before. On Qwen3-14B: 341 before
the event at 3e-5, 422 and 631 before the two at 2e-5. No run here clips its gradient. Adam turns one such gradient
into a step of about 2 times the rate on every entry it touches, in one direction, for about ten updates (about
20 times the rate in all; corrected on 9 Dec from "3.2" and "30", which are the values late in a run, once the
second moment's start-up correction has run out: a simulation of Adam with one gradient 100 times the typical size
gives 1.8, 2.1 and 2.3 times the rate at steps 400, 600 and 850, and 17, 20 and 23 in all), which is why a lower
rate moved the event and did not remove it. Why the larger models
break after such an update and the smaller do not is not established; their outliers are larger against their
medians (60 to 200 times, where Qwen3-0.6B's and 1.7B's largest are 24 to 29 times).

**The change, for every arm on Qwen3-14B:** `optim.max_grad_norm: 10` (`improve.LARGE_CLIP`), the plain clip of an
update's gradient norm. 10 is about twice the median and above 97% of updates at 2e-5 (steps 100 to 800: median
4.9, 95% under 7.4, 3.0% above 10). The rate stays at 2e-5. Run names carry `-clip10`.

This is a third change to the recipe on this model in one night, each made after seeing a run fail. It is not
tuning for a lower KL: no run has finished, every arm takes each change, and each was the standard answer to what
the log showed. But it does mean the recipe for Qwen3-14B was found on Qwen3-14B's own seed-42 training curves.

For Qwen3-8B this opens a question that is the lead author's: its baselines ran without a clip, one of them through
such an event, and the method's remaining seeds would be exposed to the same. See the hand-over.

## Qwen3-8B in the same recipe, one run lost, and what the last run is (9 Dec, 03:45 to 07:15 UTC)

**The stable recipe on Qwen3-8B.** With the clip, the frozen model in half precision, fused Adam, the lean probe and
the sliced gradients (`large_configs(recipe="stable")`), a Qwen3-8B run takes 2.1 to 2.7 hours of training and 45.7
GiB, against 7.25 hours and 76 GB in the first recipe. A pair at 128 a layer on seed 42 (the method and the tracked
cut-off) was launched at 03:50 to check that the method is still the best arm when every arm is clipped.

**The cut-off's run was lost.** It took its last training step at 06:05:45; its host restarted the container at
06:06:43, during the run's final probe and before its checkpoint was written. Nothing was left to score. Its
training log is on the laptop. The machine is recorded as a bad host and was destroyed at 07:06 (3.36 hours, about
$4.80).

**What is known without it** (seed 42, 128 a layer):

- The method in the stable recipe: test KL at exactly K 0.5390, against 0.5370 in the first recipe (+0.4%).
- The cut-off in the stable recipe: training KL over its last 500 updates 0.5800, against the method's 0.5499 (the
  method 5.2% lower; lower in every 500-step window from step 500). On Qwen3-14B at 128 a layer the same quantity
  gave the test difference (8.4% both).
- The cut-off's training KL is 2.8% higher in the stable recipe than in the first (0.5644), and the method's is
  not (+0.5%). One run each; the cut-off's three first-recipe seeds span 2.5% on test. Read as: not established
  whether the stable recipe costs the baseline something. Against the better of the cut-off's two recipes the
  method's margin on this seed is 2.1% to 2.5%.

**The last run.** At 07:05 the credit was $13.83, with $4.9 committed to runs in flight: one more Qwen3-8B run
(about $3.50) fits above the $4 floor, a Qwen3-14B run (about $5.40) does not. Three candidates, and what each would
add:

1. The lost cut-off run again. Turns a training-KL difference of 5.2% into a test number. Predictable.
2. Top-k in the stable recipe at 128 a layer on seed 42. The arm has not run clipped on either model. At 128 a
   layer its two first-recipe runs that went through no excursion (seeds 0 and 1; highest 50-step mean 1.03 and 1.30
   nats) scored 0.5846 and 0.6062, 3.6% and 9.9% above the cut-off of their seed; the method's 0.5390 on seed 42 is
   7.8% below the lower of them. Unlikely to change the order, not measured.
3. **The method on seed 0 at 64 a layer**: the cell that collapsed on the cluster on 5 Dec (count 6.41 times K,
   multiplier 192, the mask ending at 0.46 of its budget, 1.1149 against top-k's 0.7197). Its log shows both
   failures named since: the overshoot from the first updates, and gradients of norm 658 and 1,803 at steps 395 to
   407. The report of 8 Dec lists "whether tracking prevents that collapse" as not known. The same seed gives the
   same batches, so the run meets the same updates.

Chosen: 3. It is the outcome least predictable from what is measured, and the one that decides whether the
cluster's Qwen3-8B runs can be expected to hold on every seed ("lower in every seed" is half of the pass rule). Its
baselines on that seed are the cluster's first-recipe runs (top-k 0.7197, tracked cut-off 0.6878). Predictions:
`runs/il8-joint-cut-track-bw0.5-thr0.005-fresh-b1-corr3e-05-clip10-K2304-s0/hypothesis.md`.

**Not run for lack of credit:** top-k in the stable recipe on either model; the cut-off in the stable recipe on
Qwen3-8B to a score. Both are in the cluster's list.

**The cluster's check on a rented machine (06:58 to 07:13).** `bash scripts/cluster/run_day.sh check` at commit
155fd2e on an A100 80 GB: `CHECK OK il8` (30 updates and a small scoring; peak 45.7 GiB), `CHECK OK il14` (peak
69.2 GiB), and the saving step refusing because no token is on a rented machine, as intended. The script downloaded
Qwen3-8B itself. Not exercised there: the environment's installation and the token file's build (both were on the
machine already; both ran on the cluster on 5 Dec from the same lines).

**The arms that had not run on Qwen3-14B (07:13 to 07:40, the same machine).** Short runs (30 updates and a small
scoring, the check's size) from `derive_cluster.py il14 120 --check --tracked`: top-k at 128 a layer peaks at 66.5
GiB; at 256 a layer top-k 66.5, the method 69.2, the tracked cut-off 71.1. Every arm at the plan's largest count
fits an 80 GB card with 8 GiB to spare. Logs: `logs/remote/l14a-checks/`. The machine was destroyed at 07:41.

## The seed-0 run past the steps of the collapse (9 Dec, 07:53 UTC): those gradients were the collapse's own

Read at step 649 of `il8-joint-cut-track-bw0.5-thr0.005-fresh-b1-corr3e-05-clip10-K2304-s0`, from its training log,
before any score exists.

- **The count holds.** Highest 50-step mean 1.27 K (steps 0 to 49), then 0.95 to 1.01 K; multiplier at most 1.65 and
  under 0.4 from step 300; mean threshold 1.01 to 1.02. The collapsed run of 5 Dec had 2.19 K over its first 250
  steps, a multiplier of 33 by step 300 and thresholds at 2.0 times the cut-off.
- **At steps 392 to 410 this run's gradient norms are 4 to 7 and its training KL 0.76 to 1.16.** The collapsed run
  met 658 at step 395 and 1,803 at step 401 on the same batches, and its count went to 8 K at step 402.

So the two failures I listed for that run in its hypothesis are one. The gradients of 658 and 1,803 are not in the
data: the same contexts give ordinary gradients when the count is under control. They arose in a run whose
multiplier had wound up to 33, whose penalty term (2 to 7 nats) was several times its KL, and whose thresholds stood
at twice the cut-off. Tracking the cut-off removes that state, and with it those gradients; the clip had nothing
to do at those steps (a norm of 7 is under it).

What this changes in what is written above and elsewhere:

- "The seed that collapsed without tracking had 658 and 1,803 just before" (the section on the clip) stays true as
  an observation and is withdrawn as an example of an outlier update breaking a run. The examples that stand are
  the baselines': on Qwen3-8B, 6 of the 16 baseline runs of 5 Dec went through a 50-step window above 2 nats (five
  of top-k's eight, one of the cut-off's), with the count at K throughout, and in five of the six the first step
  above 3 nats comes within 15 updates of a gradient norm of 262 to 1,210. And Qwen3-14B's four unclipped runs.
- Outlier batches that are in the data do exist: on seed 42 the updates near steps 608 to 621 and 806 to 843 have
  gradient norms of 57 to 364 in clipped runs of both models and of both arms (the same four contexts an update
  on both models).
- The two runs of the method without tracking that went above 2 nats (seed 0 at 64 a layer, seed 42 at 32) belong
  to the count's control, not to this list.

Still open for this run: its last 4,350 updates and its score (about 10:20).

## Settings on the large models

The cluster's, unchanged on Qwen3-8B: the correction at 3e-5 for every arm (not tuned on either model; on Qwen3-14B
2e-5 for every arm after the event described above), 20,000 contexts, 5,000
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
