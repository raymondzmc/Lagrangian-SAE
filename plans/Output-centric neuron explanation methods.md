# Output-centric neuron explanation methods

Dec 15, 2026 · @Raymond

## Overview

Output-centric interpretability splits into two stages: generating an explanation of what a neuron does to the model's output, and scoring that explanation by intervening on the neuron. Activation-based methods explain a neuron by the inputs that make it fire. Output-centric methods explain it by the tokens, concepts or loss it changes downstream.

This matters for a neuron mask that preserves output KL. Activation-based scores can rate a neuron highly even when its effect on the output is weak or hard to describe. For example, Llama-3.1 MLP neurons score 89.8 on input-based evaluation but only 39.0 on output-based evaluation ([Gur-Arieh et al.](https://arxiv.org/html/2501.08319v2)). The scoring methods below differ on one design choice: whether they normalize away the size of the neuron's effect. Methods that keep effect size reward strong output effects, and methods that normalize it reward only describable ones.

## Explanation generation

### MaxAct (activation-based baseline)

MaxAct is the standard input-side method and the baseline every output-centric paper compares against. An explainer LLM reads a neuron's top-activating text excerpts and writes a description of what makes it fire. Some versions also include excerpts from lower activation quantiles. This is the explain step of [Bills et al. (OpenAI, 2023)](https://openai.com/index/language-models-can-explain-neurons-in-language-models/) and of EleutherAI's Delphi pipeline ([Paulo et al., ICML 2025](https://proceedings.mlr.press/v267/paulo25a.html)). Transluce's MaxAct++ uses a fine-tuned explainer and reaches 89.8 on input-based evaluation for Llama-3.1-8B-Instruct MLP neurons, but only 39.0 on output-based evaluation ([Gur-Arieh et al.](https://arxiv.org/html/2501.08319v2)). Include it as a control so the input-versus-output gap can be measured for your own neurons.

### VocabProj (logit-lens projection)

VocabProj explains a neuron from its weights alone. The neuron's output vector (its row of the MLP down-projection, or a feature's decoder vector) is multiplied by the unembedding matrix. The 50 most promoted and 50 most suppressed tokens go to an explainer LLM (GPT-4o mini in the paper), which writes a description ([Gur-Arieh et al., ACL 2025](https://arxiv.org/html/2501.08319v2)). It costs one matrix multiply and needs no data. Its weakness is that it ignores everything between the neuron and the unembedding, so it does poorly in early layers. Its output scores rise with depth.

### TokenChange (logit change under clamping)

TokenChange measures the neuron's real downstream effect instead of a linear projection. The neuron is clamped to a high value on 32 random 32-token prompts from The Pile. The method records each vocabulary token's mean logit change against the unclamped run, and the 20 most affected tokens go to the explainer ([Gur-Arieh et al.](https://arxiv.org/html/2501.08319v2)). It takes about two forward passes per neuron. Because the effect passes through all later layers, it captures what attention and later MLPs do to the neuron's write, which VocabProj misses.

### Ensembles of input and output evidence

The ensembles combine both kinds of evidence, and in the Gur-Arieh experiments they were the best overall. Ensemble Raw puts the top-activating sentences and the top tokens into one explainer prompt. Ensemble Concat writes separate input and output descriptions and concatenates them. On Gemma-2 residual SAE features, Ensemble Raw scored 66.6 input and 64.9 output, against 56.6 and 49.2 for MaxAct. Asking an LLM to summarize the separate descriptions into one did worse than plain concatenation.

### WeightLens (weight-only, no explainer LLM)

WeightLens describes transcoder features purely from weights ([Golimblevskaia et al., 2025](https://arxiv.org/html/2510.14936v2)). It projects a feature's encoder vector onto the embedding matrix (what it reads) and its decoder vector onto the unembedding matrix (what it writes). Candidate tokens are then confirmed with a forward pass. No explainer LLM or dataset is needed for the core description. The cost is coverage: only about 59% of GPT-2 features, 33% of Gemma-2-2B features and 25% of Llama-3.2-1B features get a confirmed description. The same paper's CircuitLens instead clusters a feature's activating inputs by the circuit that drives them before explaining.

### J-lens (neuron as a context-gated steering vector)

Anthropic's 2026 neuron-basis work reads each MLP neuron by its output vector through the J-lens ([Shone and Dunlap, Nov 2026](https://alignment.anthropic.com/2026/neuron-basis-theory/)). The output vector is decomposed into a sparse set of at most 25 token directions, so the neuron reads as "when gated on, push these tokens." The J-share, the fraction of the output vector those directions explain, works as a readability score. Low-J-share neurons (1 to 21% depending on the model) are harder to read. The authors call the J-lens a proxy and note its known weaknesses.

### Circuit-profile descriptions (Goodfire)

Goodfire's pipeline describes each neuron by both the upstream neurons that drive it and the downstream neurons that read it ([Goodfire, Nov 2026](https://www.goodfire.com/research/neurons-as-an-interpretable-basis)). On Qwen3.6-35B-A3B, each firing is profiled by its gate and up drivers and suppressors, estimated from earlier neurons' writes. Downstream readers are estimated with a first-order propagation. Firings are clustered into a median of 19 subcircuits per activation pole, and Claude Opus 5.5 writes three descriptions per subcircuit: the mechanism, the in-text meaning and the token pattern. This is the most expensive method here, but it ties each description to a specific downstream effect.

### Causal predicates (where the neuron matters)

This method explains where a unit matters for the loss, not where it fires ([Marin-Llobet and Heimersheim, 2026](https://arxiv.org/pdf/2607.02964)). The model runs once normally and once with the unit zeroed, and per-token KL between the two is computed. The positions covering the top 90% of cumulative KL, each with ±8 tokens of context, go to an LLM (Gemini 3 Flash by default). The LLM writes 100 candidate Python predicates f(tokens, pos) → bool, each with a one-line description. The paper applies this to individual weights, but it carries over to neurons directly. For a KL-preserving mask it is the most natural fit, because the evidence fed to the explainer is the same KL signal the mask optimizes.

## Explanation scoring

### Simulation, detection and fuzzing (input-side baselines)

These three are the standard input-side scores and should be reported next to any output score. In simulation ([Bills et al.](https://openai.com/index/language-models-can-explain-neurons-in-language-models/)), an LLM predicts per-token activations from the explanation, and the score is the Pearson correlation with the true activations. Detection and fuzzing ([Paulo et al., ICML 2025](https://proceedings.mlr.press/v267/paulo25a.html)) ask a scorer to classify held-out contexts as activating or not, or to say whether highlighted tokens are the ones that fire. Fuzzing agreed best with human ratings (Spearman 0.69). [Oikarinen et al. (ICML 2025)](https://arxiv.org/abs/2506.05774) show that correlation passes their sanity checks only with uniform sampling, not top-and-random sampling. None of these measure the output side, so a neuron with strong but indescribable output effects can still score well.

### Intervention scoring (Paulo et al.)

Intervention scoring checks whether the explanation predicts what happens to generations when the neuron is perturbed ([Paulo et al.](https://arxiv.org/html/2410.13928v3)). For each prompt, the subject model produces one clean and one intervened continuation. The intervention strength is set so every unit causes the same average KL between intervened and clean logits. A scorer LLM then computes the log-probability of the explanation given each continuation. The score is the average gap, log P(explanation | intervened) − log P(explanation | clean). The method is available in EleutherAI's Delphi library. Because strength is fixed in KL, it rewards describable effects, not large ones. In the paper it correlated slightly negatively with fuzzing, which confirms it measures something different.

### Steering discrimination (Gur-Arieh output evaluation)

This is the output evaluation from [Gur-Arieh et al. (ACL 2025)](https://arxiv.org/html/2501.08319v2). The neuron is clamped at four increasing strengths on three open-ended prompts, and two random neurons are steered the same way. A judge LLM (GPT-4o mini) gets the explanation and three sets of generations and must pick the target neuron's set. Chance is 1/3. As with intervention scoring, clamp strengths are chosen so the KL from the unsteered model is held fixed, so effect size is removed. Typical numbers are about 66 for residual SAE features and 35 to 50 for MLP features.

### FADE faithfulness (steering concept rate)

[FADE (Puri et al., 2025)](https://arxiv.org/html/2502.16994) has four scores, and faithfulness is the output one. The subject model continues 50 random prompts for 30 tokens while the unit's activation is multiplied by factors from −50 to +50. A judge LLM rates how often the described concept appears in each set. With R the concept rate at each factor and R₀ the rate with the unit zeroed, the score is max(max(R) − R₀, 0) / (1 − R₀). It is only computed when clarity and responsiveness, the input-side scores, are at least 0.5. Strength is not KL-normalized, so units with larger effects can score higher. Gemma-2-2B MLP neurons score about 0.01, against about 0.17 for SAE features, so neurons have a low bar.

### Output score (Arad et al.)

The output score from [Arad et al. (2025)](https://arxiv.org/html/2505.20063v2) needs no explanation and no judge. It measures whether steering a unit makes its own top logit-lens token more likely. The unit is steered by a factor of 10 on the neutral prompt "In my experience,". The score is the gain in P = (1 − rank/|V|) · p for the unit's top logit-lens token, against the unsteered run. It takes one forward pass. Units with high input scores and units with high output scores are mostly different units, and output units concentrate in later layers. Filtering out low-output-score features roughly tripled SAE steering success on AxBench. It scores the unit's output coherence, so pair it with a judged metric when the claim is about explanations.

### Explanation-grounded KL recovery (simulate and patch)

This metric scores an explanation by how much of the neuron's real effect on output KL it can rebuild. An LLM simulates the neuron's token-by-token activations from the explanation alone. The simulated values replace the real ones, and the KL to the original model's logits is measured. [Goodfire (Nov 2026)](https://www.goodfire.com/research/neurons-as-an-interpretable-basis) report that simulation recovers 73% of the KL damage that a perfect-reader ceiling restores on Qwen3.6-35B-A3B. The page gives no exact formula. [Paulo and Belrose (2025)](https://arxiv.org/html/2501.18838v1) ran the same idea on a whole Pythia-160M transcoder. Fully simulated latents only matched zero-ablation, mainly because of false positives, but top-scoring latents beat random ones. A normalized form is below; it keeps a mask's lower real KL from being mistaken for better explanations.

```latex
R = \frac{\mathrm{KL}_{\text{ablate}} - \mathrm{KL}_{\text{sim}}}{\mathrm{KL}_{\text{ablate}} - \mathrm{KL}_{\text{true}}}
```

### Predicate CE recovery (conditional ablation)

This scores the causal predicates from the generation section by conditional ablation ([Marin-Llobet and Heimersheim, 2026](https://arxiv.org/pdf/2607.02964)). The unit is ablated everywhere and then restored only where the predicate fires, giving CE\_f, or only where it does not fire, giving CE\_¬f. With CE₀ the clean loss and ΔCE the full ablation effect, recovery = 1 − (CE\_f − CE₀)/ΔCE and inverse = 1 − (CE\_¬f − CE₀)/ΔCE. The score is min(recovery, 1 − inverse), and the predicate may fire on at most half of positions. A unit counts as interpretable at 0.75 or above, rescored on 10 held-out corpus slices. Units with ΔCE below about 10⁻⁶ sit at the noise floor and are unreliable. Robust rates were 15.0% of weights in Gao et al.'s sparse model, against 1.5% for a dense model and 0.4% for Pythia-70m.

## Comparison of scoring methods

The main difference between scoring methods is whether a stronger output effect can raise the score.

| Scoring method | Side | Judge LLM | Effect size | Cost per neuron |
| --- | --- | --- | --- | --- |
| Simulation / detection / fuzzing | Input | Yes | Not involved | Low |
| Intervention scoring | Output | Yes (log-prob) | Normalized (fixed KL) | Medium |
| Steering discrimination (Gur-Arieh) | Output | Yes | Normalized (fixed KL) | Medium |
| FADE faithfulness | Output | Yes | Counts | High (many generations) |
| Arad output score | Output | No | Counts | One forward pass |
| Explanation-grounded KL recovery | Output (loss) | Yes (simulator) | Normalized if R is used | High (simulation per token) |
| Predicate CE recovery | Output (loss) | Yes (writes predicates) | Normalized by ΔCE | Medium (two ablation runs per predicate) |

## Recommended protocol for the Lagrangian neuron mask

At the same neuron budget, compare the mask with each baseline on one effect-size-sensitive score and one normalized score. That shows the selected neurons have both larger and more describable output effects.

1. Select neurons with the mask and with each baseline (activation top-k, attribution top-k, random-k) at matched budget k. Also compare at matched output KL, following Braun et al.'s matched-CE design.
2. Generate three explanations per neuron: MaxAct, VocabProj plus TokenChange, and the Ensemble Raw of both. Optionally add causal predicates from per-token ablation KL.
3. Score input-side with detection, fuzzing and uniform-sample simulation correlation on held-out data.
4. Score output-side with one effect-size-sensitive metric (Arad output score or FADE faithfulness) and one normalized metric (Gur-Arieh steering discrimination or intervention scoring).
5. Make explanation-grounded KL recovery R, or predicate CE recovery, the headline score, since it is measured in the same KL currency the mask optimizes.
6. Run controls: a random-neuron set, the same pipeline on a randomly initialized model ([Heap et al.](https://arxiv.org/abs/2501.17727)), at least two explainer and scorer models, several seeds, and paired bootstrap 95% confidence intervals. Autointerp's signal-to-noise ratio is only about 1.8 ([Chanin, 2026](https://www.alphaxiv.org/abs/2605.18229)).
7. Break results down by layer, because output-type neurons concentrate in later layers. A mask that shifts the layer mix could otherwise look better for that reason alone.

## Sources

- [Gur-Arieh et al., Enhancing Automated Interpretability with Output-Centric Feature Descriptions (ACL 2025)](https://arxiv.org/html/2501.08319v2)
- [Paulo et al., Automatically Interpreting Millions of Features in LLMs (ICML 2025)](https://proceedings.mlr.press/v267/paulo25a.html)
- [Bills et al., Language models can explain neurons in language models (OpenAI, 2023)](https://openai.com/index/language-models-can-explain-neurons-in-language-models/)
- [Puri et al., FADE: Why Bad Descriptions Happen to Good Features (2025)](https://arxiv.org/html/2502.16994)
- [Arad et al., SAEs Are Good for Steering – If You Select the Right Features (2025)](https://arxiv.org/html/2505.20063v2)
- [Golimblevskaia et al., Circuit Insights: Towards Interpretability Beyond Activations (2025)](https://arxiv.org/html/2510.14936v2)
- [Shone and Dunlap, Returning to the Neuron Basis for Interpretability, Part 1 (Anthropic, Nov 2026)](https://alignment.anthropic.com/2026/neuron-basis-theory/)
- [Goodfire, Neurons as an Interpretable Basis (Nov 2026)](https://www.goodfire.com/research/neurons-as-an-interpretable-basis)
- [Marin-Llobet and Heimersheim, Individual Parameters in Weight-Sparse Transformers Appear Interpretable (2026)](https://arxiv.org/pdf/2607.02964)
- [Paulo and Belrose, Partially Rewriting a Transformer in Natural Language (2025)](https://arxiv.org/html/2501.18838v1)
- [Oikarinen et al., Evaluating Neuron Explanations: A Unified Framework with Sanity Checks (ICML 2025)](https://arxiv.org/abs/2506.05774)
- [Heap et al., Automated Interpretability Metrics Do Not Distinguish Trained and Random Transformers (ICLR 2026)](https://arxiv.org/abs/2501.17727)
- [Chanin, Are Sparse Autoencoder Benchmarks Reliable? (2026)](https://www.alphaxiv.org/abs/2605.18229)
