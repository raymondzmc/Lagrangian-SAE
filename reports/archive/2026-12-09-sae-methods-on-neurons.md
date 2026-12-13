# Why SAE and transcoder methods do not transfer trivially to MLP neurons: the mechanism

9 Dec 2026. No model was run for this report. The older numbers are from runs already in `runs/`; the per-neuron
statistics in section 2 are new and were read from the buffers of kept checkpoints (section 8). Mask arms keep K
neurons a token on average over tokens; top-k keeps the same count at every token. "KL" is the KL divergence from the
unmodified model's next-token distribution to the modified model's on held-out text, with every MLP sparsified at
once. Statements marked *inferred* are explanations we have not tested directly.

## 1. The concern, and the answer in short

**The concern.** A neuron mask is "an SAE whose dictionary is fixed to the model's own weights". SAE and transcoder
methods already have sparsifying activations and sparsity controls. Apply one to the neurons and you are done.

**The answer.** An SAE latent and an MLP neuron are different kinds of unit, and SAE methods are built around what a
latent is.

- A latent is a variable that training has **made** sparse: one-sided, exactly zero when off, normalised in scale,
  with a decoder fitted to the sparse code, at one site.
- A neuron is a **dense, signed, unnormalised** variable in a network that was trained to use all of its neurons at
  every token, in every layer.

So "which neurons are on" is not given by the unit, as it is for a latent. It has to be defined, and every choice in
that definition (where zero is, what unit a magnitude is measured in, how many per token, what makes up for the rest,
what the loss is) is a place where the SAE default is wrong for neurons. We measured each one. The sparsifying
activations of SAEs do transfer in one line, and they are our baselines; they give about half of the method's gain.
The other half came from changing those defaults.

## 2. The two units side by side

An SAE or transcoder latent: `f_j = act(w_j · x + b_j) >= 0`, output `sum_j f_j d_j + b`, with `|d_j| = 1`, and `w`,
`b`, `d` trained under the sparsifier.

A neuron of a gated MLP (Qwen3): `a_i = SiLU(g_i · x) * (u_i · x)`, output `sum_i a_i w_i`, with `g`, `u`, `w` fixed
by pretraining, which used no sparsifier.

| | SAE or transcoder latent | MLP neuron | Measured on our models |
|---|---|---|---|
| D1. Value when "off" | Exactly zero, by the activation | No off state: a product of two signed quantities, non-zero at every token | A kept neuron at 64 a layer is a tail event: the layer's cut-off is 6.3 (Qwen3-0.6B) and 9.9 (Qwen3-1.7B) times a typical neuron's mean absolute deviation |
| D2. What the "off" units do | Nothing | They carry part of the layer's output | 35% to 40% of what a corrected layer writes comes from the offset and the bypass, not from the kept neurons |
| D3. Scale | Set by training (unit-norm decoder) | Whatever pretraining left | Neurons' typical deviation spans a factor of 4.4 within a layer (95th over 5th percentile, median layer; up to 18 and 107) and 11 to 25 across layers |
| D4. What reads the sparse code | A decoder trained on it | The rest of the network, which never saw it | Released transcoders: 0.04 to 1.3 nats for most single layers, 8.6 and 11.7 nats for all 28 |
| D5. Count per token | Free to be trained into the dictionary | A property of the token | The count's standard deviation over tokens is 21% to 26% of its mean; the top tenth of tokens get 2.1 to 2.5 times the bottom tenth |
| D6. What compensates for sparsifying | The dictionary itself | Only an added correction, which changes the activations being selected | A fixed cut-off's count drifts to 1.2 to 2.6 times K as the correction trains; on Qwen3-8B the count tripled in 50 updates |

Each row is taken in turn below: the mechanism, the measurement, which SAE default it breaks, and what the method does.

## 3. The six differences

### D1. A neuron has no off state

**Mechanism.** A latent's activation is zero below its threshold, so "active" is a fact about the unit. A neuron's
value is a gate times a linear read of the input. It is signed (half of our neurons have a negative mean, half a
positive one) and continuous through zero. Zero is not special to it. Its mean is: the neuron spends its time near
its mean, and what it tells the next layer is how far it is from it.

**Measurement.** At 64 kept neurons a layer (2.1% of a layer on Qwen3-0.6B, 1.0% on Qwen3-1.7B) the cut-off is 6.3
and 9.9 times the median neuron's mean absolute deviation (median over layers; range 3.7 to 10.6 and 4.7 to 28.6). A
kept neuron is a large excursion of a dense variable, not a unit that switched on.

The mean of one neuron is small against its deviation (median |mean| over mean absolute deviation: 0.19 and 0.16;
above 0.5 for 14% and 9% of neurons). But 98% to 99% of a layer is dropped at every token, and those means add up.

**What it breaks.** Every SAE activation sets a dropped unit to zero and measures magnitude from zero.

- Untrained top-k with dropped neurons at zero, against at their mean: KL 3.43 against 2.07 at 5% of neurons on GPT-2
  small, 3.26 against 1.43 at 10%; 2.66 against 1.93 on Qwen2.5-0.5B (three seeds).
- The published neuron recipe (zero for dropped, ranking by |activation|) is no better than ours even with a trained
  offset that can absorb a constant: level at three settings, 10.7% worse at the fourth (three seeds).

**The method.** A dropped neuron takes its mean. A magnitude is the distance from the mean.

### D2. The neurons that are not kept still do work

**Mechanism.** In an SAE the off units contribute nothing, so the sparse code is the whole signal. In an MLP the
thousands of small activations sum to a vector that the network relies on. *Inferred:* each small activation is a
smooth function of the layer's input, and the sum of thousands of them is close to its first-order expansion, a
constant plus a linear map of the input. The few large activations are where the layer is non-linear.

**Measurement.**

- With top-k alone, KL is 2.63 at 64 a layer on Qwen3-0.6B. A constant and two linear maps a layer (the trained
  correction) bring it to 0.43. For the method: 0.95 to 0.36 on Qwen3-0.6B, 1.22 to 0.47 on Qwen3-1.7B.
- Of the norm of what a corrected layer writes, the kept neurons supply 0.60 to 0.65, the offset 0.24 to 0.29, the
  bypass from the layer's input 0.07 to 0.17 (64 a layer, both models).
- The affine part is not enough alone: with no neuron kept, the correction gives KL 1.56 (Qwen3-0.6B, round 1 of the
  improvement loop).

**What it breaks.** An SAE method has no term for the bulk, because a dictionary has none. The nearest thing, a
transcoder's skip connection, is trained on reconstruction, and reconstruction is the wrong target here (D4).

**The method.** A trained correction on every layer (the re-mixing matrix, bypass and offset of Shabalin and
Piotrowski), trained on the output KL together with the thresholds.

### D3. A neuron's size is in the model's units, not its own

**Mechanism.** SAE training normalises every latent: the decoder column has unit norm, so an activation's size is
its contribution, and one threshold scale and one kernel width fit all units. A JumpReLU threshold is naturally "per
unit, in the unit's own scale". Neurons are not normalised. Their typical deviation spans a factor of 4.4 within a
layer and 11 to 25 across layers. So there are two candidate units for a neuron's threshold: its own scale ("kept
when unusually large for this neuron"), or the layer's ("kept when large for this layer").

**Measurement.** The learned thresholds say which. Regress, within each layer, the log of a neuron's learned
absolute threshold on the log of its own typical deviation. A slope of 1 means thresholds proportional to each
neuron's own scale; 0 means one absolute threshold a layer.

| | Slope after training, median over layers (range) |
|---|---|
| The method (thresholds start as one cut-off a layer, slope 0), Qwen3-0.6B | 0.20 (0.06 to 0.28) |
| The method, Qwen3-1.7B | 0.12 (0.01 to 0.29) |
| The direct JumpReLU port (thresholds start at each neuron's own percentile), Qwen3-0.6B | 0.64 (0.45 to 0.76) |

Trained on the same loss, the thresholds settle near the layer's unit: a neuron matters when its excursion is large
in absolute terms, with a mild allowance for its own scale. The port starts at the other end and, in the same
number of steps, gets only part of the way. Its thresholds travel 0.99 of their starting size (1.65 on Qwen3-1.7B),
the method's 0.33 (0.40), and its kept set stays far from the largest magnitudes: 0.725 of its kept neurons are among
the largest of their token and layer (0.609 on Qwen3-1.7B), against 0.863 for the method on both models.

The thresholds still differ by neuron in the end: the 5th to 95th percentile spans 0.74 to 1.72 of the layer's
cut-off on Qwen3-0.6B and 0.91 to 1.92 on Qwen3-1.7B. One threshold a layer is not the answer either.

**What it breaks.** The per-unit threshold of JumpReLU and gated SAEs, carried over as it is. Removing only the
change of unit from the method costs 5.5% and 5.7% KL on Qwen3-0.6B and 13.4% and 11.3% on Qwen3-1.7B (64 and 128 a
layer, seed 42). On Qwen3-1.7B the port ends behind an untrained cut-off (0.5359 against 0.5191, seed 42).

**The method.** Every neuron of a layer is measured in the layer's cut-off, every threshold starts at 1, and the
thresholds learn the departures.

### D4. Nothing downstream was trained to read the sparse code

**Mechanism.** An SAE's decoder is fitted to the sparse code at its one site, and reconstruction at that site is
the goal. A sparsified MLP feeds 27 further layers that were trained on dense outputs. An error in one layer changes
the inputs, the activations and therefore the selection of every later layer. Errors compound, and a small
reconstruction error is not the same as a small change in what the model does.

**Measurement.**

- The released transcoders, trained on reconstruction at each site: replacing one layer costs 0.04 to 1.3 nats for
  most layers (1.2 to 4.6 for layers 0 to 2); replacing all 28 costs 8.60 and 11.70 nats, with benchmarks at chance.
  Our arms at 32 neurons a layer cost 0.46 to 0.72.
- Reconstruction error does not rank our arms by KL. Single-layer FVU at 64 a layer on Qwen3-0.6B: top-k 0.469,
  cut-off 0.482, the method 0.487; the method's KL is the lowest by 16%.
- Adding per-layer reconstruction to the correction's loss, as published, halves the FVU (0.234 against 0.469) and
  does not lower the KL: within 1% to 5% at three settings, 10.7% worse at the fourth (three seeds).

**What it breaks.** The reconstruction objective and the one-site view. Calibration too: a later layer's cut-off has
to be set with the earlier layers already sparsified, which a per-site method never does.

**The method.** One loss, the KL at the model's output, with every layer's mask and correction in the same pass, and
one budget for the whole model.

### D5. How many neurons a token needs is a property of the token

**Mechanism.** For a dense variable with a fixed cut-off, the number of neurons past the cut-off differs by token.
TopK removes that variation by decree. An SAE trained under TopK can adapt its dictionary to the decree. Neurons
cannot adapt, so the decree costs something.

**Measurement.**

- At 64 a layer the count's standard deviation over tokens is 21% to 26% of its mean. The top tenth of tokens get
  about 2,450 to 2,750 neurons, the bottom tenth about 1,100 to 1,150.
- The tokens that get the most are the hardest: their median KL is 1.4 to 2.1 times the bottom tenth's.
- Freeing the count, with nothing else changed or trained, is worth 5% to 9% KL (the tracked cut-off against top-k,
  both with the correction, three seeds).

**What it breaks.** TopK as the default. BatchTopK is the SAE mechanism that fits here, and its analogue is our
second baseline. This is the part of the concern that is right (section 5).

**The method.** The count is held on average over tokens, not at each token.

### D6. Selection and compensation are coupled, so the count has to be held actively

**Mechanism.** In an SAE the dictionary is what adapts, and it is trained with the sparsifier in the loop. For
neurons the compensation is the correction (D2). It sits downstream of each layer, and as it trains it changes the
inputs of the later layers and so the activations being thresholded. A selection rule fixed in advance stops keeping
what it was set to keep.

**Measurement.**

- A cut-off calibrated once drifts to 1.2 to 2.0 times its count on Qwen3-0.6B and 1.6 to 2.6 times on Qwen3-1.7B.
- On Qwen3-8B the method's count tripled within 50 updates while its thresholds were still at 1, its runs ended 11% to
  25% under budget, and one seed collapsed. Letting each layer's cut-off follow the batch repaired it (one seed).
- A correction trained on a finished mask with frozen thresholds left the count 12% to 33% off its budget.
- A penalty does not hold a count. A constant coefficient matches the multiplier only when tuned to land on the
  budget (KL 0.3391 against 0.3394, GPT-2 small, 5%); a quarter or four times that coefficient gives 0.48 and 1.20
  (one seed). Hard-concrete gates ended with 1.5 to 17 times K open (KL 4.0 to 7.5; a static gate, so this also
  tests a fixed subset of neurons).

**What it breaks.** Tuning a penalty coefficient by sweep, and any rule calibrated once.

**The method.** A multiplier updated by dual ascent holds the mean count at K, thresholds and correction are trained
together from the first step, and on the large models the layer's cut-off follows the batch. The multiplier is the
one component that came from our SAE work unchanged.

## 4. What each SAE method becomes on neurons, and what it scored

Test KL at exactly K, 64 neurons a layer, each arm at its rate chosen on validation; three seeds unless named.

| SAE mechanism | On neurons | Which difference it ignores | Qwen3-0.6B | Qwen3-1.7B |
|---|---|---|---|---|
| TopK, nothing else (seed 42) | Top-k per layer per token | D2, D5 | 2.6327 | not run |
| JumpReLU thresholds, nothing else (seed 42) | Learned per-neuron thresholds, own scale | D2, D3 | 0.9881 | not run |
| TopK + trained correction | Top-k + correction | D5 | 0.4310 | 0.5632 |
| BatchTopK-like + trained correction | Tracked cut-off per layer + correction | per-neuron differences (D3) | 0.4012 | 0.5331 |
| A learned threshold per layer + correction (seed 42) | One trained threshold a layer | per-neuron differences (D3) | 0.3873 | not run |
| JumpReLU thresholds + correction | Per-neuron thresholds, own scale + correction | D3 | 0.3776 | 0.5359 (seed 42) |
| The method | Per-neuron thresholds in the layer's unit + correction | - | 0.3632 | 0.4707 |
| Reconstruction-trained dictionary | Released transcoders, every layer | D4 | 8.5959 | 11.7012 |

Seed 42 alone, for the single-seed cells: Qwen3-0.6B top-k 0.4282, cut-off 0.3964, per-layer threshold 0.3873, port
0.3769, the method 0.3573; Qwen3-1.7B top-k 0.5475, cut-off 0.5191, port 0.5359, the method 0.4726.

The order follows the differences. Each arm that respects one more of them is lower, and the direct port, which
has per-neuron thresholds but the wrong unit, loses to the arm that has the right unit and no per-neuron thresholds
at all on the larger model.

## 5. What the concern gets right

- **About half the gain is the trivial part.** Respecting D5 alone, with nothing trained in the selection, puts the
  cut-off 7% to 8% below top-k on Qwen3-0.6B and 5% to 9% on Qwen3-1.7B. The method is 12% to 16% below top-k.
- **The trained thresholds add 2% to 12% over that cut-off**, lower in every seed, but under the 15% rule we set
  ourselves. By our own definition the method does not "beat" the cut-off at any setting.
- **The gains are in KL.** At equal KL the method's task behaviour (benchmark agreement, IOI, top-1 agreement) is
  level with top-k's or slightly behind; the KL gain comes mostly from the hardest tokens.
- **On the large models the lead over the cut-off rests on one seed** (5.8% to 8.4% on Qwen3-14B, 2.5% to 7.1% on
  Qwen3-8B after the repair).

The claim the evidence supports: the SAE toolbox supplies the baselines and about half the gain. The rest came from
treating neurons as what they are: dense, signed, unnormalised units in a network trained without a sparsifier.

## 6. What was not run

| Not run | What the mechanism predicts | Nearest evidence |
|---|---|---|
| BatchTopK exactly as published (the top B times K of a batch in training, a fixed threshold at inference) | The same as our tracked cut-off, which differs only in following the batch with a running average | The cut-off untrained, learned and tracked (section 4) |
| An L1 penalty on neurons | It shrinks every activation towards zero, the wrong resting point (D1), and sets a trade-off, not a count (D6) | The fixed-coefficient runs (D6). On SAEs, an L1 or tanh surrogate lost by 0.02 to 0.34 explained variance at k = 16 in our screen of 13 Nov (two or three settings an arm) |
| A Gated-SAE gate | With the dictionary fixed, a gate per neuron is a per-neuron threshold with its own scale: the port of D3 | A trained scale per neuron inside top-k was harmful from scratch (6% gain only from a trained baseline) |
| Selection trained on reconstruction alone | Lower FVU, higher KL (D4) | The reconstruction term in the correction's loss; the transcoders |

These predictions are arguments, not results. The two cheapest to test on the current setup are the exact BatchTopK
rule and reconstruction-only selection (8 runs, about $6). They are proposed, not approved and not scheduled.

## 7. Limits of this report

- The per-neuron statistics of section 2 come from the calibration batches stored in each checkpoint: 128 contexts of
  256 tokens on Qwen3-0.6B, 32 on Qwen3-1.7B. They are means and mean absolute deviations; we did not measure the
  shape of the activation distributions, so "tail event" in D1 rests on the ratio of the cut-off to the typical
  deviation, not on a fitted distribution.
- The slope of D3 is measured at the end of training, on seed 42. The port's starting slope was not kept (its
  thresholds start at per-neuron percentiles); the comparison is between where the two arms end.
- The explanation in D2 (the bulk is close to affine in the layer's input) is inferred from what the correction
  recovers. We did not fit the bulk directly.
- D1 and D6 rest partly on the earlier setup (GPT-2 small and Qwen2.5-0.5B, no trained correction, some single-seed
  cells, some cells flagged off budget in training and scored at a matched count).
- With the correction every gap shrinks: a learned per-layer threshold is 32% to 79% behind per-neuron thresholds
  without it (GPT-2 small and Qwen2.5-0.5B) and 8% behind the method with it (Qwen3-0.6B, seed 42).

## 8. Sources

| Numbers | Where |
|---|---|
| Per-neuron mean and mean absolute deviation; cut-offs; learned thresholds; the slope of D3 | The `baseline`, `scale` and `threshold` buffers of `checkpoint.pt` in `il06-topk-rcorr-fresh-b1-lr0.0001-K1792-s42`, `il06-joint-fresh-b1-lr0.0001-K1792-s42`, `il06-joint-cut-bw0.5-thr0.005-fresh-b1-ck-K1792-s42`, `il17-topk-rcorr-fresh-b1-lr0.0001-ck-K1792-s42`, `il17-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-ck-K1792-s42` |
| Count by token and KL by decile of the count | `behaviour.json` of the method's and the tracked cut-off's seed-42 runs at `K1792` on both models |
| Qwen3-0.6B and Qwen3-1.7B arms, ablation, output shares, single-layer FVU, kept-set diagnostics, Qwen3-8B and Qwen3-14B | `plans/archive/2026-11-27-improvement-loop-report.md` |
| Published recipe on three seeds; transcoders and their single-layer diagnostic; behaviour at equal KL | `plans/archive/2026-12-03-fixed-kl-and-task-behaviour-tables.md` |
| GPT-2 small and Qwen2.5-0.5B: untrained top-k and its zero-off variant, fixed coefficients, the static gate, per-layer thresholds | `reports/archive/2026-11-25-all-arms.md` |
| The static gate's missed budget; the frozen-threshold correction's drift | `reports/archive/2026-11-19-summary-and-icml-assessment.md` |
| The SAE screen | `reports/archive/2026-11-13-screen.md` |
| Seed-42 test KLs of section 4 | `eval_matched.kl` in each run's `final.json` |
