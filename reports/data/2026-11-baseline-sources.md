# Baseline arms against their published sources (Task 12, 17 Nov 2026)

Ours: plan section 4, `src/lsae/trainables/mask.py`, `configs/neurons-gate{1,2}`. Sources read on 17 Nov (arXiv HTML/PDF, GitHub).

## 1. `L-pct` against CATS (Lee et al. 2024)

**(a) Published.** arXiv 2404.08763v4, sections 4.1 and 4.2 (https://arxiv.org/html/2404.08763). For each gated-MLP block, the threshold is `t = min{t' : F(t') >= k}`, where F is the empirical CDF of `|SiLU(x W_gate)|` and k is the target sparsity. F comes from "a random subset of the training data, limited to only 500 data points". An activation below t is set to 0, and only the gate path is thresholded. Thresholds are fixed before any fine-tuning. The zero-shot variant does no training; the other variant adds LoRA fine-tuning.

**(b) Ours.** One threshold per layer on `|a - b|` (b is the mean activation; for Qwen, a is TransformerLens `hook_post = act(gate) * up`), set so the layer keeps K/layers per token. A common scale is then solved on the masked model.

**(c) Differences.**
- We threshold `|a - b|` with a mean off value; CATS thresholds `|SiLU(gate)|` with zero ablation. Not weaker.
- Calibration size. The plan says 1M tokens. The configs use `calibration_batches: 4`, which is 32,768 tokens on both models; CATS uses 500 sequences. Not weaker (about 100M values per layer).
- Clean or masked. The plan says "clean", but `prepare` sets each layer's threshold with the earlier layers already masked. CATS does not say which. Not weaker, but the plan's text is wrong.
- We have no LoRA variant. This matches CATS zero-shot.

**(d) Change.** No code change. Correct the plan's arm row to "32,768 calibration tokens, each layer set with earlier layers masked".

## 2. `topk-greedy` against TEAL (Liu et al. 2024)

**(a) Published.** arXiv 2408.14690v3, section 4.3 and Algorithm 1 (https://arxiv.org/html/2408.14690). Within each Transformer block, sparsity is allocated among its seven matrices (`W_q, W_k, W_v, W_o, W_gate, W_up, W_down`). All seven start at 0%. Each step tries an increment `delta_i = alpha * F / f_i` on each matrix and commits the one with the lowest block-output error `||Y_gt - Y_hat_i||_2`. It runs while the block sparsity P < 1 and records (p, P) at each step. "We assign the same block-level sparsity level to every Transformer block." Sparsification is a magnitude threshold on each matrix's input, with dropped values set to 0.

**(b) Ours.** Per-layer top-k. Moves of m neurons between layers, scored on end-to-end KL, one calibration batch per iteration (36 batches, about 0.29M tokens), at most 3 x layers iterations.

**(c) Differences.**
- TEAL allocates within a block across matrices and never moves budget between layers. Ours moves budget between layers. With only the MLP's output-projection input sparsified, TEAL has one matrix per block, so its greedy step has nothing to choose and it reduces to uniform per-layer magnitude thresholds, which is `L-pct`.
- TEAL scores with a local L2 error; ours uses the model's KL. TEAL uses thresholds; ours uses a fixed top-k.
- Ours is not weaker: it searches a superset of TEAL's choice (uniform) under the target loss.

**(d) Change.** Relabel the arm "greedy cross-layer allocation (ours, after TEAL's greedy idea)". In the paper, call `L-pct` the faithful CATS/TEAL analogue. No code change.

## 3. `topk-uniform+corr` and `M-dual+corr` against Shabalin and Piotrowski (arXiv 2610.24521)

**(a) Published.** Section 2.2, Figure 3(a) and Appendix A.1 (https://arxiv.org/html/2610.24521). Let y be the top-k-pruned MLP output, with top-k taken layer-wise on sign-split activations (section 2.1) and k in {32, 64, 128} (A.4). They train "a linear map applied to the pruned MLP output, ŷ = W_recon y". The variants in A.1:
- `recon`: "ŷ = W_recon y + b with identity initialization" (a d_model x d_model map).
- `recon+skip`: "adds a learnable skip connection from the layer input, ŷ = W_recon y + W_skip x + b".
- `recon+skip+rank1`: adds per-neuron, sign-gated rank-1 terms.

All variants are "trained jointly on a per-layer FVU loss and a KL regularization loss" (the KL is scaled to match FVU, after Karvonen 2025) against the original model. Training: FineWeb, 10k steps, batch 32, sequence length 128, gradient accumulation 4 (about 164M tokens), learning rate 1e-4, 200 warmup steps, no decay; Muon on matrices and Adam on 1-D parameters. `recon` alone brings KL below transcoders; added terms "improve FVU but not KL".

**(b) Ours.** `ŷ = y + W x + b` per layer, with x the ln2 output and W (d x d), b started at zero. Trained on KL only, mask frozen, 20.5M tokens (GPT-2) or 10.2M (Qwen), Adam at 1e-4 or 1e-3.

**(c) Differences.**
- **Main difference, likely weaker.** Ours is their skip term alone, with W_recon frozen at the identity. Their KL gain comes from W_recon on the masked output, which our arm lacks.
- Loss: they use FVU plus KL; we use KL only. Not weaker for a KL comparison.
- Length: theirs is 8 to 16 times longer, with Muon. Possibly weaker.
- Input x, one map per layer, frozen mask: match or not weaker.

**(d) Change, before the arm's first run.** Add `correction: "recon_skip"` (`ŷ = R_l y + S_l x + b_l`, with R_l = I, S_l = 0, b_l = 0):
- In `config.py`: `NeuronMaskSection.correction: Literal["linear", "recon_skip"] | None`.
- In `NeuronMask.__init__`: `self.recon_weight = nn.Parameter(torch.eye(d).repeat(L, 1, 1))` when `recon_skip`.
- In `_correct`: `base = written @ self.recon_weight[layer] if recon else written; return base + mlp_in @ self.correction_weight[layer] + self.correction_bias[layer]`.
- In `load_mask`: add `"recon_weight"` to `own`.

It starts equal to the masked model. Run both corrected arms with it; keep the current form as a labelled ablation; report the token gap.

## 4. `HC-static` against Louizos et al. 2018, Edge Pruning and Gallego-Posada et al. 2022

**(a) Published.**
- Louizos et al. (arXiv 1712.01312v2, section 4 and eq. 12 and 13, https://arxiv.org/html/1712.01312v2): gamma = -0.1, zeta = 1.1, beta = 2/3. Expected L0 is `sum sigmoid(log alpha - beta log(-gamma/zeta))`. Test gate is `ẑ = min(1, max(0, sigmoid(log alpha)(zeta - gamma) + gamma))`. log alpha starts at N(mean, 0.01), with the mean set so `alpha/(alpha+1)` is about the network's original dropout rate. "a single sample of the gate z for each minibatch".
- Edge Pruning (arXiv 2406.16778, section 3 and Appendix A; code `princeton-nlp/Edge-Pruning`, MIT licence): the same distribution. The code starts log alpha at N(10, 0.01), so every gate is open. The loss is `L_KL + lambda1 (t - s) + lambda2 (t - s)^2`, with the lambdas raised by gradient ascent and the target t ramped linearly from 0 over 2,500 of 3,000 steps. Mask learning rate 0.8 with Adam. Binarisation: a binary search for the threshold that gives the target sparsity.
- Gallego-Posada et al. (arXiv 2208.04425, section 3 and Appendix A.1, J; code MIT licence): the inequality constraint `E||z_g||_0 / #g <= epsilon_g`, with multipliers started at 0, gradient ascent and "dual restarts" (the multiplier is reset to 0 when the constraint is met). At test time each gate is replaced by its median.

**(b) Ours.** The same distribution and expected count. One sample per token. log alpha starts at an expected count of exactly K (about -4.5 at 5%), with no ramp. An upper-bound constraint on the count with a PI controller started at 0. Learning rate 0.03 or 0.1. At inference, the top-K log alpha, binary.

**(c) Differences.**
- Starting at the target with no ramp. Every published recipe starts dense (Edge Pruning) or near the dropout rate. Ours starts with about 95% of gate samples clamped at 0, where the gradient on log alpha is zero. **Likely weaker.**
- Learning rate: ours is 8 to 27 times below Edge Pruning's 0.8. Possibly weaker.
- Top-K binary against Edge Pruning's binary search: the same ranking. Not weaker.
- Per-token samples: lower variance than per minibatch. Not weaker.
- The PI upper bound is close to Gallego-Posada. Not weaker.

**(d) Change.** Add `HardConcreteMask.init_log_alpha: float | None = None`, set to 10.0. Ramp the count target linearly from all neurons to K over the first 80% of steps (2,000 of 2,500 on GPT-2, 4,000 of 5,000 on Qwen), as an objective `target_ramp_steps`. Change the learning-rate grid to {0.1, 0.8}.

## 5. EAP-IG as run in MIB (Mueller et al. 2025)

**(a) Published.** arXiv 2504.13151v2, sections 2, 3.1, 3.2 and Appendix C (https://arxiv.org/html/2504.13151); code at `hannamw/MIB-circuit-track`.
- **Size (eq. 2).** The weighted edge count `|C| = sum_{(u,v) in C} |N_u ∩ N_C| / |N_u|`, normalised by the number of possible edges. Including a node counts as including all its outgoing edges. Nodes are attention heads and MLP submodules.
- **Faithfulness.** `f = (m(C) - m(∅)) / (m(N) - m(∅))`, with m the logit difference under counterfactual inputs and ∅ the fully ablated model. CPR is the area under f, CMD the area between f and 1, both by the trapezoidal rule at k in {.001, .002, .005, .01, .02, .05, .1, .2, .5, 1}.
- **Method.** EAP-IG-inputs with Z = 5 and counterfactual patching is the best method overall. Ablation is counterfactual patching throughout.
- **Splits.** Train, validation and public test are released on Hugging Face; the private test set is reached only through the leaderboard. IOI is 10k/10k/1k/1k and MCQA 110/50/50/50.
- **Results released.** For GPT-2 small, IOI only. For Qwen2.5-0.5B, IOI and MCQA. Qwen and Gemma are "not evaluate[d] on Arithmetic" because of digit tokenisation.
- **Neurons.** The paper's footnote 8 calls a neuron "a single dimension of any hidden vector". In the code (`EAP-IG/src/eap/graph.py`), `neurons_in_graph` has shape `(n_forward, d_model)`: neurons are the output dimensions of each node, not MLP hidden units.
- **Licences.** Code is Apache-2.0 (MIB repos) and MIT (EAP-IG). Data: IOI MIT; MCQA and ARC Apache-2.0; the arithmetic cards declare no licence.

**(b) Ours (gate 4).** Per-token MLP-neuron masks; IOI, arithmetic and MCQA on both models.

**(c) Differences.**
- A d_mlp neuron mask is not a valid MIB circuit. Scoring one needs Eq. 2 extended to `N_u` = d_mlp, plus a rule for attention edges. If all attention edges are kept, they dominate the size.
- Per-token masks are not static circuits.
- The tasks we plan on Qwen (arithmetic) and on GPT-2 (arithmetic, MCQA) have no MIB results.

**(d) Change.** Keep only arm B's task-level static mask for MIB. Record in the pilot note that size uses "Eq. 2 with N_u = MLP hidden units; attention edges [rule]", and label it as not leaderboard-comparable. Restrict the targets to GPT-2 IOI and Qwen IOI and MCQA.

## 6. Edge Pruning as run in MIB

**(a) Published.** MIB does not run Edge Pruning. Its mask-based method is UGS (Li and Janson 2024), run with `alestolfo/optimalablation/edge_pruning_unif_mib.py` (`reg_lamb = 0.001`; no licence on that repo). Its continuous mask alpha becomes the edge scores. Bhaskar et al.'s own method is described in section 4 above.

**(b) Ours.** The plan says "against ... Edge Pruning; baseline numbers from MIB's released results".

**(c) Difference.** There are no MIB numbers for Edge Pruning. Its code (MIT) has GPT-2 and Llama models and none for Qwen.

**(d) Change.** Use UGS as the mask baseline from MIB's released results. Run Edge Pruning ourselves on GPT-2 IOI only, if at all.

## Not found or not read

- Shabalin and Piotrowski: whether every layer is replaced at once; how x is normalised; Figure 12's numbers.
- TEAL: its calibration token count.
- CATS: its calibration sequence length.
- Edge Pruning: the last 17k characters of the HTML were not read.
- MIB: Appendix D.2's details beyond Z = 5; the leaderboard's exact submission checker.
