# Threshold controller, free gate under KL, and cross-layer gate: the plan

Received from the lead author on 2026-11-14 and committed before any run it governs. The
text below is the spec as received; only its closing offer to save it as a file is left
out. Pass rules are not edited after results; a change to this file is its own commit,
made before the results it governs are looked at, and named in the report.

Four things changed in merging, flagged so they can be vetoed:

- **Hand-over start is now the default**, not a 128-context arm. A small-gain controller cannot follow the fast early drift of the cut (its L0 error is about elasticity × drift ÷ gain); BatchTopK's cut can.
- **The free-gate arm is the hybrid gate from the earlier plan**, so its frozen-threshold control is an exact ablation. A BatchTopK MSE-only control (K0) sizes the KL effect.
- **Stage 3b runs whatever the price spread is.** The spread is recorded first as a prediction, which tests the proxy instead of trusting it.
- **Spending caps replace dates:** $15 Pythia, $40 T1, $45 cross-layer. Change them as you like.

### Rules for every stage

- **Margins.** The screen's: 0.005 EV and 5% relative loss increase. A lead counts only if it holds in every seed.
- **Matched L0.** Compare at realised L0 within 1% of k on held-out data. Where a gate has a free scalar, re-solve it at evaluation and report L0 before and after.
- **Freeze.** Method settings are fixed after stage 2. Any pilot a candidate gets, BatchTopK gets too. Pass rules are not edited after results.
- **Seeds and data.** Three seeds unless stated; same data order across arms.
- **Logging.** Per step: L0, threshold or common scale, elasticity, BatchTopK's batch cut, dead and dense share. At evaluation: EV, loss increase, KL, realised L0.
- **Stops.** Deviations go to STATUS.md. Stop and report if a cap would be exceeded.
- **Order.** Stages 1 and 2.1 start at once. Stages 3, 4a, 4b and 5a start when stage 2 passes. 4c and 5b run only if 3b passes.

### Components to build

**A. Normalised dual step** (replaces `gthr`'s fixed step)

```
ε_b = [L0(θ ÷ 1.05) − L0(θ × 1.05)] / (2 · ln 1.05 · L0(θ))     # this batch; guard L0 = 0
ε   = EMA(ε_b, decay 0.99), clamped to [0.5, 50]
log θ ← log θ + (c / ε) · clip(log(L0 / k), −1, 1)              # c = 0.2
```

Test: frozen model, θ within 10% of the batch's exact cut, c = 1, ε = ε_b. One update lands within 3% of the exact cut.

**B. Hand-over start**

- First 10% of steps: gate with BatchTopK's batch cut q, and keep m = EMA(log q, decay 0.99).
- At hand-over: set θ = exp(m), then run A. Log the cut's drift d per step and the predicted L0 error ε·d/c.
- Test: before hand-over the run is bit-identical to BatchTopK.
- `gthr-v2` = `gthr` + A + B.

**C. Hybrid gate** (per-latent thresholds free, budget held)

```
θ_i = τ · θ_i⁰ · exp(δ_i)                  # θ_i⁰ from the checkpoint, δ = 0 at start
g = ∂loss/∂δ,  c_δ = ∂L0/∂δ                # both through the bw-0.03 estimator, same batch
λ = max(0, −(g · c_δ) / (c_δ · c_δ))
δ ← optimiser step on (g + λ · c_δ)        # threshold optimiser settings of warm-10+bw-0.03
m = mean(δ);  δ ← δ − m;  log τ ← log τ + m
log τ ← component A, with L0 under the full gate
```

Test: with δ frozen the run is bit-identical to "thresholds frozen up to τ".

**D. KL fine-tune**

- Start from a final checkpoint. Use fresh contexts in the same order for every arm: 20% more tokens on Pythia, 5% at T1 scale.
- `loss = 0.5 · (MSE + α · KL)`, `α = stopgrad(MSE / (KL + 1e-8))`, with KL(clean ‖ spliced) on next-token distributions and the reconstruction spliced at the hook. Karvonen's recipe balances the two terms per batch in this way.
- Constant learning rate, picked per arm from {1e-5, 5e-5, 2e-4} on seed 0 at k = 64.
- Arms:
  - **K0:** BatchTopK, MSE only.
  - **KA:** BatchTopK, KL+MSE.
  - **KB:** `warm-10+bw-0.03` checkpoint with C and δ frozen.
  - **KC:** the same with δ free.
- Implementation check: KA should beat K0 on loss increase by more than the margin in every seed. Karvonen reports a 20 to 50% smaller cross-entropy gap for this kind of fine-tune. If it does not, check the KL direction, the splice position and that α is detached before reading the other arms.
- Dense check: count latents firing on more than 10% of tokens. By Karvonen's evidence the gain is mostly low-rank: a rank-2 LoRA on the dictionary already gets over half of it. A free gate can buy that fix by making two latents dense. If KC has more dense latents than KA in any run, rerun all four arms with a zero-initialised rank-2 linear adapter on the reconstruction, and apply the pass rule to those runs.

**E. Price per latent**

`h_i = mean over tokens where latent i fires of (d_i · ∇x CE)²`, on at least 1M held-out tokens, live latents only. Report the 10th, 50th and 90th percentiles, the 90th-to-10th ratio, and rank correlations with firing rate and mean activation.

### Stage 1. Reads (no training)

- **Batch sweep:** realised L0 per cell and per-seed EV at 8 contexts. For the 128-context `gthr` runs, label each L0 trace as ringing, one-sided early excursion, or clean.
- **Elasticity:** A's formula on held-out batches, for trained Pythia and T1 checkpoints at k = 16 and 64.
- **Cut noise:** coefficient of variation of BatchTopK's per-batch cut at 8, 32 and 128 contexts.
- **Price:** E on BatchTopK and `warm-10+bw-0.03` checkpoints at k = 16 and 64. Record the prediction for 3b before running it: a ratio under 3 predicts a fail, over 10 a pass.

### Stage 2. Controller (batch-sweep setup, k = 16 and 64)

- **2.1 Diagnostics, existing code:**
  - `gthr` at 128 contexts with dual step 0.03 a step (6 runs).
  - BatchTopK and `gthr` for 2,312 steps at 8 and 32 contexts, everything else per step as in the 128-context row (24 short runs).
  - `warm-10+bw-0.03` at 8 and 128 contexts (12 runs).
- **2.2 New controller:**
  - `gthr-v2` at 8, 32 and 128 contexts (18 runs).
  - `gthr` + A without B, with θ started at the first batch's exact cut, at 128 contexts (6 runs).
- **2.3 Sensitivity, report only:** c = 0.05 and 0.5 at 32 contexts (12 runs).
- **Rule:** `gthr-v2` is within both margins of BatchTopK in all six cells, with realised L0 within 1% of k. On a pass, freeze c = 0.2 and the 10% hand-over.
- **On a fail:** one retry with an adaptive hand-over (hand over when ε·d/c falls below 2%), logged as extra design attention. If it still fails only at 128 contexts, continue and state the limit in steps. If it fails at 8 or 32 contexts, stop and report.
- **Also report** which of step size, step count or batch size explains the original 128-context loss.

### Stage 3. Pythia tests

- **3a High L0 (9 runs):** k = 128 for BatchTopK, `gthr-v2` and `warm-10+bw-0.03`. Add sparse probing and the decoder-projection score (2508.16560) to the readouts. This is exploratory: report a difference only if it holds in every seed.
- **3b Free gate under KL (24 fine-tunes plus pilots):** K0, KA, KB and KC at k = 16 and 64.
- **Rule for 3b:** at matched L0, KC's loss increase is more than 5% below KA's and KB's in every seed at both budgets. Report EV, dead and dense share beside it, and whether stage 1's prediction held.

### Stage 4. T1 scale (GPT-2 small layer 8, existing optimiser settings for every arm)

- **4a (18 runs):** k = 16 and 64 for BatchTopK, `gthr-v2` and `warm-10+bw-0.03`.
- **4b (about 20 runs):** k = 128 and 256 for the same three with 2 seeds, plus a tanh-penalty JumpReLU swept over 4 coefficients with 2 seeds and interpolated to matched L0. Run sparse probing and decoder projection at all four budgets.
- **4c (20 fine-tunes, only if 3b passed):** K0 to KC at k = 64 (3 seeds) and k = 128 (2 seeds), under the same rule as 3b.
- **Rule for 4a:** report a tie if both candidates are within both margins at both budgets, and a lead only beyond the margin in every seed.

### Stage 5. Cross-layer (the T4 setup, total L0 120 and 240)

- **5a (12 runs):** cross-layer BatchTopK against `gthr-v2`, with one threshold across all layers on the same score BatchTopK ranks by. Both follow the same budget schedule.
- **Scoring:** BatchTopK four ways (training mode; the published per-latent estimate from 2611.09233; quantile-matched per-latent thresholds; one calibrated global threshold). `gthr-v2` is scored as trained. Existing T4 arms are compared without rerunning.
- **Readouts:** realised total and per-layer L0 against target, FVU, loss increase with all layers replaced, dead share.
- **Rule:** claim "one gate for training and inference" if `gthr-v2` is within 1% of target L0 and within both margins of BatchTopK's training-mode score, while every deployable BatchTopK gate misses L0 by more than 1% or loses more than a margin.
- **5b (only if 3b passed):** KL fine-tune of both arms and of the hybrid gate, with KL taken on the model with all layers replaced. The circuits landscape write-up records KL improving while the replacement score fell in its one transcoder fine-tune. Report the replacement score if the transcoders load in circuit-tracer, and say so if it was not measured.

### Stage 6. Report

- One report with a table per stage, the frozen settings, every deviation and the spend per stage.
- A one-page summary of what each leg supports under the rules above: dictionaries (tie, lead, or free-gate result), transcoders (budget hit, one gate), and the unifying claim only if 3b and 4c both passed.
- Venue and framing stay with the lead author.

### Do not add

- **Removed by the screen:** gate gradient into the encoder, budget schedules for single dictionaries, kernels above 0.1, a multiplier on the dead share.
- **Ruled out on the literature:** firing-rate ceilings on dense latents, an error-targeted mode as a claim, per-token gradient selection.
- **Deferred:** double-width arms, SynthSAEBench, the MSE-only hybrid arm.

### Out of scope here

The T3 neuron-mask ablations (fixed coefficient at the multiplier's converged value, plus the TopK-Guided and WiSparse baselines) run under their own plan and still decide the ICML case.

Sources:
- [Revisiting End-To-End Sparse Autoencoder Training: A Short Finetune Is All You Need](https://arxiv.org/pdf/2503.17272)
- [The Circuits Research Landscape: Results and Perspectives, August 2025](https://www.neuronpedia.org/graph/info)
