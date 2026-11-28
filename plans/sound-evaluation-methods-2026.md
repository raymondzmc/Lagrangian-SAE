# Sound evaluation methods for sparse features and neurons (2026)

27 November 2026

## Summary

Four evaluation methods came through the audits of 2026 in usable shape and were relied on by papers accepted this year. Each answers a different question, and none is enough alone.

| # | Method | Question it answers | Works for | Main caution |
|---|---|---|---|---|
| 1 | KL and loss with the replacement spliced in | Does the sparse version still behave like the model? | SAEs, transcoders, neurons | Says nothing about whether units are interpretable |
| 2 | Sparse probing on the 113-task benchmark | Do single units line up with known concepts? | Any unit with an activation | Small gaps are noise; random controls come close with one unit |
| 3 | Circuit faithfulness and completeness against size (and MIB) | Do a few units explain one behaviour? | Neurons, SAE features | Per task, and everything outside the circuit is set to its mean |
| 4 | Causal intervention against a supervised baseline | Does changing a unit change the output as described? | Any unit | Sparse units usually lose to difference-in-means when the concept is known |

A careful paper reports method 1 on every arm, method 2 with seeds and a random control, and at least one of methods 3 and 4. Section 6 lists the controls all of them need. Section 7 lists the metrics to keep out of the evidence, with the reason for each.

This report draws on notes taken on 12 November 2026 and on searches of 25 to 27 November. Several papers were read in part; section 9 says which.

## 1. KL and loss with the replacement spliced in

**What it asks.** If the sparse version takes the place of the original component during a forward pass, how far does the model's output move?

**Procedure**

1. Run the original model on held-out text and store its next-token distribution at every position.
2. Run it again with the sparse version in place: the SAE's reconstruction at one site, the transcoder's output for an MLP, or the masked neurons for an MLP.
3. Report, averaged over tokens:
   - **KL divergence** from the original distribution to the sparse model's, in nats.
   - **Loss increase:** the sparse model's cross-entropy minus the original's.
   - **Loss recovered:** (loss with the component ablated minus loss with the sparse version) divided by (loss with the component ablated minus the original loss). 1 is perfect, 0 is no better than ablation.
   - **Top-1 agreement** with the original model's prediction.
4. Also report the per-layer reconstruction error (fraction of variance unexplained) of each replaced output.

**Settings that must be stated**

| Setting | Why it matters |
|---|---|
| Ablation baseline for loss recovered: zero or mean | The two give different numbers and are not comparable across papers |
| Every layer replaced at once, or one at a time | All-at-once is the stricter test; errors compound across layers |
| Error term on or off | With the error term added back, any replacement looks perfect |
| Scoring text, number of tokens, context length, positions dropped | Shabalin and Piotrowski drop the first two positions and score on 200 batches of FineWeb |
| Measured active count per layer | The nominal setting and the count on the scoring text can differ |
| Whether either side was trained on this measure or this text | A method trained on KL has an advantage on KL |

**Why it counts as sound.** In the [benchmark audit of May 2026](https://arxiv.org/abs/2605.18229), these measures separated real differences from run-to-run noise better than anything else tested. Signal-to-noise was 14.2 for reconstruction error, 10.4 for KL and 8.4 for cross-entropy, against 5.4 to 6.6 for the best probing metric and 1.8 for automated interpretability. The audit recommends reporting them by default.

**Known limits**

- Reconstruction error and KL can rank methods in opposite orders. In [Shabalin and Piotrowski](https://arxiv.org/abs/2610.24521), transcoders win on reconstruction error and corrected neurons win on KL.
- A curve of fidelity against sparsity cannot be read as evidence of interpretability. The [rate-distortion audit](https://arxiv.org/abs/2605.14694) (NeurIPS 2026) makes this point directly.
- A dense side path can carry the result. A skip connection or a trained linear correction lowers KL without any sparse unit doing the work, so report what share of each layer's output comes from the sparse units.

**Used by.** Goodfire's neuron report (loss and KL on 8.4M tokens of web text), Shabalin and Piotrowski (KL and reconstruction error against active count), Sanity Checks (explained variance and cross-entropy), PolySAE (loss recovered).

## 2. Sparse probing on the 113-task benchmark

**What it asks.** Can a handful of units, chosen for a concept, predict that concept? If a concept is carried by one or a few units, the basis has separated it cleanly.

**Dataset.** The 113 binary classification datasets curated by [Kantamneni et al.](https://arxiv.org/abs/2502.16681) (ICML 2025), released at `github.com/JoshEngels/SAE-Probes` and packaged as [`sae-probes`](https://pypi.org/project/sae-probes/). Each dataset is a list of prompts with a yes/no target. Use this set, not SAEBench's default probing, which covers far fewer datasets.

**Procedure**

1. Run the model on every prompt and read the units' activations **at the last token**, so the information needed for the label is already in the context.
2. On the training split, rank units by the absolute difference in mean activation between the two classes. Keep the top k.
3. Fit an L1-regularised logistic regression on those k units only, with the regularisation chosen by cross-validation.
4. Score on the test split (AUC, or F1 as in "Sparse but Wrong") and average over the 113 tasks.
5. Repeat for k = 1, 5 and 16.

The package also offers harder settings (scarce training data, class imbalance). The normal setting is the one papers report.

**How large a difference is real**

| Comparison | Smallest reliable gap |
|---|---|
| One seed, k = 1 | 0.004 |
| One seed, k = 5 | 0.008 |
| Three seeds | about 1.6 standard deviations |
| Five seeds | about 1.0 standard deviation |

These thresholds are from the [audit](https://arxiv.org/abs/2605.18229), which measured a run-to-run variation of 0.2% for this metric.

**Why it counts as sound.** It is the one benchmark metric outside the fidelity measures that passed all three of the audit's tests: low noise on re-runs, agreement with ground truth on synthetic data, and the ability to tell training runs apart. The audit calls it the most reliable metric it tested.

**Known limits**

- **Random controls come close with one unit.** In [Sanity Checks](https://arxiv.org/abs/2602.14111) (NeurIPS 2026), dictionaries with frozen random directions scored 0.69 against 0.72 for trained ones on top-1 probing. With five units the gap widened to between 3% and 8%. That test used SAEBench's default probing; the 113-task version has not been run against the same controls.
- **It barely separates variants of one architecture.** Expect it to distinguish kinds of unit, not small training changes.
- **A dense probe wins.** A linear probe on the raw activations beats sparse units on this benchmark's own terms, so report it as the ceiling.
- **Mixed result in the rate-distortion audit.** [That audit](https://arxiv.org/abs/2605.14694) found SAEBench's sparse probing the least misaligned of nine metrics for TopK dictionaries (0.35, where 0 is faithful and 0.5 is random) but not for ReLU ones (0.71).

**Applying it to neurons or a mask**

- Units are the MLP neuron activations after masking; for a transcoder, its feature activations at the same layer.
- Probe one layer at about two thirds of the depth, as Shabalin and Piotrowski do, plus an early and a late layer if cheap.
- Controls: k random units, and the dense probe.
- The package is built around SAE objects and a fixed list of models, so activations for other models may have to be cached by hand.
- The benchmark uses contexts of up to 1,024 tokens; shorter contexts should be stated.

**Used by.** "Sparse but Wrong" (ICML 2026; k = 16, three seeds per setting), Shabalin and Piotrowski (k = 1, 4, 16), PolySAE (ICML 2026; SAEBench's version with one unit).

## 3. Circuit faithfulness and completeness against size

**What it asks.** Can a small set of units account for one behaviour of the model, and is that set the only route to it?

### Faithfulness and completeness curves

This is the protocol of [Marks et al.](https://arxiv.org/abs/2403.19647), used by [Arora et al.](https://arxiv.org/abs/2601.22594) (ICML 2026 spotlight) for neurons.

1. Choose a task with a scalar measure of behaviour, m. For subject-verb agreement it is the logit difference between the singular and plural verb.
2. Score every unit by an attribution method on a training set. Arora et al. use 300 prompt pairs per subtask.
3. Take the top-scoring units as the circuit C, and vary its size by moving the score threshold.
4. On held-out prompts (40 per subtask), compute two numbers, with every unit outside the kept set replaced by its **mean** activation:
   - **Faithfulness:** (m with only C kept, minus m with everything ablated) divided by (m of the full model, minus m with everything ablated).
   - **Completeness:** the same ratio with C itself ablated and everything else kept.
5. Plot both against circuit size. A perfect circuit has faithfulness 1 and completeness 0. The method that gets there with the fewest units wins.

Reference result: about 200 MLP neurons reach near-perfect faithfulness on subject-verb agreement in Llama 3.1 8B.

### MIB

[MIB](https://arxiv.org/abs/2504.13151) (ICML 2025) is the only standard benchmark for this.

| Item | Detail |
|---|---|
| Models | GPT-2 small, Qwen2.5-0.5B, Gemma-2-2B, Llama-3.1-8B |
| Tasks | Indirect object identification, arithmetic, multiple-choice question answering, ARC |
| Ablation | Activations from a counterfactual prompt |
| CPR | Area under the faithfulness curve across circuit sizes; higher is better |
| CMD | Area between the faithfulness curve and 1; lower is better |
| Sizes | From 0.1% to 100% of the model's edges; a node counts by the fraction of its neurons kept |
| Strongest baselines | EAP-IG on average; mask optimisation is competitive |

Arora et al. report a CMD of 0.08 for their attribution method. Qwen3 is not covered.

### Smallest circuit at a fixed loss

[Weight-sparse transformers](https://arxiv.org/abs/2511.13653) use a variant: prune to the smallest set of nodes that reaches a target task loss (0.15), with pruned nodes frozen at their mean. They then ablate only the circuit to show it is necessary as well as sufficient.

### Settings that must be stated

- The ablation: mean, counterfactual or zero. Zero ablation pushes activations off-distribution and is reported only as a side result.
- Whether the circuit is fixed per task or traced per prompt.
- The attribution method and the train and test split.
- Whether an error term is included (for SAE features it usually is; for neurons there is none).

### Known limits

- **A circuit is not a description of the model.** It preserves one behaviour on one task. Everything outside it still contributes its average, so the count is far below what general text needs.
- **Few units recur across prompts.** [One 2026 study](https://arxiv.org/abs/2605.08348) finds that only a small fraction of individual neurons recur across examples of the same task, and that feature circuits are about a tenth the size of neuron circuits.
- **Baselines reviewers expect:** EAP-IG, a mask-optimisation method (Edge Pruning or UGS), and attribution top-k.

**Used by.** Arora et al. (ICML 2026 spotlight), Weight-sparse transformers (ICML 2026), CircuitLasso (EMNLP 2026; it adds edge recovery on InterpBench, where the true circuit is known).

## 4. Causal intervention against a supervised baseline

**What it asks.** If a unit means what its description says, changing it should change the output accordingly, and about as well as a direction found with labels.

**Accepted forms**

| Form | Procedure | Measure | Example |
|---|---|---|---|
| Steering score | Add a unit's direction during generation; an LLM judge rates the output | Harmonic mean of concept, instruction and fluency scores (each 0 to 2) | [AxBench](https://arxiv.org/abs/2501.17148) (ICML 2025) |
| Concept detection | Use the unit's activation as a classifier for a labelled concept | AUROC | AxBench |
| Swap or ablate with a matched baseline | Suppress one set of units and substitute another; compare with adding a mean-difference vector | Change in the targeted behaviour | [Multilingual cross-layer transcoders](https://aclanthology.org/2026.emnlp-main.2222.pdf) (EMNLP 2026) |
| Task-level intervention | Remove units tied to a spurious signal, then measure the task | Task accuracy, leakage of the spurious attribute, worst-group accuracy | [CircuitLasso](https://aclanthology.org/2026.emnlp-main.1812.pdf) on Bias in Bios (EMNLP 2026) |
| Unit steering | Steer one neuron or neuron group across a dataset | Share of prompts where the output moves as predicted | Arora et al.; [Shafran et al.](https://aclanthology.org/2026.acl-long.1959/) (ACL 2026) |

**Reference numbers from AxBench.** Concept detection: difference-in-means 0.942, linear probe 0.940, SAE 0.695. Steering: prompting 0.894, SAE 0.165, and 0.508 after filtering features by their effect on the output.

**What must be in the comparison**

- A supervised baseline: difference-in-means or a linear probe direction.
- For steering, a prompting baseline.
- Random units of the same number.
- Side effects: how much unrelated behaviour moves. An [ACL 2026 paper](https://aclanthology.org/2026.acl-long.782.pdf) found that steering one SAE feature often moves several concepts at once (independence 0.32 and selectivity 0.29 on a small model).

**Known limits**

- **Sparse units lose when the concept is known in advance.** The defensible claims are parity with much less supervision, or the discovery of concepts nobody labelled. An [ICML 2026 position paper](https://arxiv.org/abs/2506.23845) draws this line.
- **Interpretability scores do not predict steering usefulness.** Across 90 SAEs the rank correlation was about 0.30 ([Wang et al.](https://arxiv.org/abs/2510.03659), ICLR 2026).
- **Cost.** A judge-based steering run takes about 15 to 23 hours per dictionary and about USD 5 in judge fees.
- **Task-level interventions are not the SCR score.** The automated SCR metric in SAEBench is noisy and should be avoided (section 7). Running the underlying task with a direct task measure and baselines, as CircuitLasso does, is a different and accepted thing.

## 5. Narrower methods

These are sound within a limited scope.

| Method | What it measures | Scope | Caution |
|---|---|---|---|
| Cross-seed consistency | Whether independent training runs find the same units: match units across seeds and average the correlation of matched pairs | Trained dictionaries; for a mask, the overlap of kept sets across seeds | High consistency does not show the units are right, only stable. [Song et al.](https://aclanthology.org/2026.acl-long.99/) (ACL 2026) argue it should be reported by default |
| Synthetic ground truth | Recovery of known features in synthetic activations built with hierarchy, correlation and superposition; scored by correlation with the true features and F1 | Trained dictionaries only | [SynthSAEBench](https://arxiv.org/abs/2602.14687) is a workshop paper; synthetic data may not match a real model |
| Replacement and completeness scores | Share of an attribution graph's paths, or of each node's input, that runs through features and not error nodes | Transcoders and neuron graphs | No shared prompt set (papers use 30 to 260 prompts); scores rise with the active count; a toy study showed a perfect score on a wrong circuit. Use at least 100 fixed prompts, report intervals, and add an intervention check |
| Interpretability sampled across the activation range | Whether descriptions hold for weak activations as well as the strongest | Any unit | A diagnostic, not a score to compare methods on |

## 6. Controls every method needs

1. **Random units.** The same number of randomly chosen units, and for dictionaries a frozen random decoder. Without this, a score cannot be told from what any set of units would get.
2. **A lower bound in the other direction.** For masks, keep the weakest units instead of the strongest. Goodfire's control of this kind raised loss by about 2.7.
3. **Seeds.** At least three, with the gap judged against the thresholds in section 2 or against the spread across seeds.
4. **Matched active count, measured.** Compare at the count actually observed on the scoring text, and state whether a unit is a whole neuron or a neuron split by sign.
5. **Equal tuning.** The baseline gets the same number of steps, the same size of tuning grid and the same loss as the method. Choose everything on validation data.
6. **Held-out text.** Neither side should have trained on the scoring text.
7. **Trained parameters.** Report how many numbers each arm trains.
8. **A dense reference.** The raw-activation probe for probing; the unmodified model for behaviour.

## 7. Metrics to keep out of the evidence

| Metric | Why | Evidence |
|---|---|---|
| SCR and TPP (SAEBench) | Too noisy, and they decline during training | Run-to-run variation of 4% to 6% for SCR and 23% to 39% for TPP; the audit recommends not using them |
| Automated interpretability score, as a measure of improvement | Barely separates trained from random; moves the wrong way in one audit; the test data can be solved without reading the explanation | Random dictionaries score 0.87 against 0.90; the most misaligned of nine metrics (0.89, where 0.5 is random); [a shortcut rule reaches 0.979 against 0.838 for the LLM scorers](https://arxiv.org/abs/2610.37676) |
| Unlearning | Misaligned in the rate-distortion audit; not covered by the other audit | 0.76 to 0.79 |
| RAVEL cause and isolation | Signal no larger than noise | Signal-to-noise 0.7 to 1.0 |
| RAVEL disentangle | Low noise but untested validity; detects gross failure only | Audit |
| Absorption | Never audited; a diagnostic of one failure mode, not a quality score | Audit |
| A sparsity-fidelity curve alone | Does not show interpretability | Rate-distortion audit; "Sparse but Wrong" |
| Judge-based steering as the headline | Insensitive to sparsity, costly, and sparse units stay below prompting | AxBench |

Some reviewers may still ask for SCR and TPP, because the SAEBench repository lists them without a warning. An appendix table that cites the audit is the low-risk way to answer.

## 8. Checklist for the neuron mask runs

**Behaviour (method 1)**

- [ ] KL, loss increase and top-1 agreement with every MLP replaced at once, at 32, 64, 128 and 256 active neurons per layer
- [ ] Per-layer reconstruction error
- [ ] A second scoring text that neither the mask nor the trained correction trained on
- [ ] Share of each layer's output that comes from kept neurons, from the bypass and from the offset
- [ ] The count needed to reach a fixed KL, per model

**Probing (method 2)**

- [ ] 5 and 16 units, three seeds (the report of 26 Nov has 16 units on one seed)
- [ ] The benchmark's 1,024-token context where memory allows (currently 256)
- [ ] Random-unit control and the dense probe

**Circuits (method 3)**

- [ ] MIB on GPT-2 small and Qwen2.5-0.5B against EAP-IG and attribution top-k
- [ ] State clearly that the mask chooses neurons per token, while MIB scores one fixed set per task

**Intervention (method 4)**

- [ ] Ablate or steer individual kept neurons, with a difference-in-means baseline and random neurons

**Controls**

- [ ] Random and inverse masks at every level
- [ ] Top-k + trained correction tuned as carefully as the mask + trained correction
- [ ] Trained numbers reported for every arm
- [ ] Unit convention stated (whole neuron or split by sign)

## 9. Sources

| Source | Venue | How far it was read |
|---|---|---|
| [Are Sparse Autoencoder Benchmarks Reliable?](https://arxiv.org/abs/2605.18229) | Preprint, May 2026 | In full |
| [Sanity Checks for Sparse Autoencoders](https://arxiv.org/abs/2602.14111) | NeurIPS 2026 | First 100,000 of 182,000 characters |
| [The Rate-Distortion-Polysemanticity Tradeoff in SAEs](https://arxiv.org/abs/2605.14694) | NeurIPS 2026 | In full, through a mirror |
| [Sparse but Wrong](https://arxiv.org/abs/2508.16560) | ICML 2026 | In full |
| [PolySAE](https://arxiv.org/abs/2602.01322) | ICML 2026 | In full, through a mirror |
| [Are Sparse Autoencoders Useful? (the 113 tasks)](https://arxiv.org/abs/2502.16681) | ICML 2025 | Method section |
| [MIB](https://arxiv.org/abs/2504.13151) | ICML 2025 | First 100,000 of 145,000 characters |
| [Language Model Circuits Are Sparse in the Neuron Basis](https://arxiv.org/abs/2601.22594) | ICML 2026 spotlight | First 100,000 of 163,000 characters |
| [Weight-sparse transformers have interpretable circuits](https://arxiv.org/abs/2511.13653) | ICML 2026 | Search extracts only |
| [Sparse Feature Circuits](https://arxiv.org/abs/2403.19647) | ICLR 2025 | Search extracts only |
| [AxBench](https://arxiv.org/abs/2501.17148) | ICML 2025 | First 100,000 of 117,000 characters |
| [Scalable Circuit Learning (CircuitLasso)](https://aclanthology.org/2026.emnlp-main.1812.pdf) | EMNLP 2026 | Summary of the full paper |
| [Constructing Interpretable Features from Compositional Neuron Groups](https://aclanthology.org/2026.acl-long.1959/) | ACL 2026 | Abstract only |
| [Multilingual cross-layer transcoders](https://aclanthology.org/2026.emnlp-main.2222.pdf) | EMNLP 2026 | Search extracts only |
| [Does higher interpretability imply better utility?](https://arxiv.org/abs/2510.03659) | ICLR 2026 | In full, through a mirror |
| [Comparing Sparsified MLPs and Transcoders](https://arxiv.org/abs/2610.24521) | NeurIPS 2026 workshop | First 200,000 of 264,000 characters |
| [Neurons as an Interpretable Basis](https://www.goodfire.com/research/neurons-as-an-interpretable-basis) | Company report, Nov 2026 | First 100,000 of 423,000 characters |
| [SynthSAEBench](https://arxiv.org/abs/2602.14687) | ICML 2026 workshop | In full |
| [How Much Do Circuits Tell Us?](https://arxiv.org/abs/2605.08348) | Venue not checked | Search extracts only |
| [Scoring Explanations Without Reading Them](https://arxiv.org/abs/2610.37676) | Preprint, Oct 2026 | Abstract only |

Where a paper was read in part or from extracts, check the detail against the paper before citing it.
