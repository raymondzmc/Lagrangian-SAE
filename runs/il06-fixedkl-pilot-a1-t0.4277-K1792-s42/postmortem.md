# Postmortem: il06-fixedkl-pilot-a1-t0.4277-K1792-s42

Step 6, attempt 1: the frozen form on Qwen3-0.6B with the constraint turned round. No count target; each kept neuron
costs coef a token; coef follows the running average of the batch KL (momentum 0.95) toward 0.4277, the comparator's
validation KL at 64 a layer (the published bypass form): coef <- max(0, coef + 1.25e-5 (0.4277 - average)), from
5e-5. Thresholds start at the 64-a-layer cut-off. Scored at the gate it trains with. Sections 1 to 6 written from the
digest and metrics.jsonl before the test number was read.

## 1. Health (observed, digest c and metrics.jsonl)

No count target to meet (the digest's "reached the count" does not apply). Eight spike windows, all before step 1,400
(digest e: steps 750, 1200, 1350), while the count was far above its end. Validation KL changes by +1.24% of itself
over the last 10% of steps (it rises a little as the count falls); the count still drifts down at the end (1,293 a
token 500 steps before the end, 1,184 at the end). No train-validation gap.

## 2. Timeline (observed)

The price sits at 0 until step 558 (the running KL above the target); the count rises from 1,774 to its peak, 5,572 a
token, at step 945; the price then rises and the count falls (3,481 at step 1,500, 2,085 at 2,500, 1,577 at 3,500).
Re-mixing at 90% of its change at step 2,250, bypass at 2,550; the selection reaches 90% of its movement at 4,350; the
multiplier is within 1% of its final value (3.6e-4 a neuron) from step 4,950.

## 3. Comparison (observed)

Validation (rows 40,400 to 40,992, gate 1): KL 0.4258 at 41.5 neurons a layer (1,162 a token). The comparator: 0.4277
at 64 a layer. Step 2's interpolation of the method's three-seed test curve at 0.4277: 39.5 a layer.

## 4. Predictions (hypothesis.md)

- pass unlikely; the count would end above 43 a layer: **refuted**: 41.5 a layer, inside the window; the pass rule
  holds (KL -0.4% of the target, within 2%; count +5% of 39.5, within 10%).
- the price at 0 for the first 1,000 steps at least: **refuted**: 0 until step 558.
- the count still falling at the end: **confirmed** (slowly: -8% over the last 500 steps).

## 5. Where the gap comes from (inferred)

The count ends near the window's top and still drifting down; a longer run, or a price that did not let the count
balloon to 3 times its start, would likely end lower. The early balloon is spent training the correction on many
more neurons than it ends with; whether that costs or helps is not measured.

## 6. Surprises

- The final price per neuron (3.6e-4) is several times the frozen form's (about 0.06 / 1,792 = 3e-5 at its end): to
  hold the KL at the target while shedding neurons the controller has to price them higher than holding a count does.
- The run passes on its first attempt: the KL-driven count lands where step 2's interpolation of separately trained
  runs put it.

## 7. Verdict

Pass. As the brief says for a pass: the 128 target and seeds 0 and 1 follow (launched), then Qwen3-1.7B. Attempt 2
(a ceiling at the starting count) was launched in parallel to save time and stopped at about step 300 once attempt 1
passed; it has no result. Test: KL 0.4245 at 41.4 a layer.
