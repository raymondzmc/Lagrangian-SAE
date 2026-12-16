# Interpretability search: ledger

One entry per measure per stage, newest last. Rules are in `2026-12-15-interpretability-search.md`.

## State

| Id | Card | Discovery | Sceptic | Confirmation |
|---|---|---|---|---|
| C1 | the module's docstring (`measures/c1_seed_agreement.py`) | — | — | descriptive |
| C2 | written 15 Dec | — | — | supporting |
| C3 | written 15 Dec | — | — | — |
| C4 | dropped 16 Dec (lead author) | not run | — | — |
| C5 | not written | — | — | — |
| C6 | not written | — | — | check |
| C7 | written 15 Dec | — | — | — |
| C8 | not written | — | — | — |
| C9 | not written | — | — | — |
| C10 | dropped 16 Dec (lead author) | Qwen3-0.6B only: no lead | — | — |
| C11 | not written | — | — | — |
| C12 | not run (underpowered) | — | — | — |

API spend so far: $0.00 of $100.

## Entries

### 2026-12-15, registration

The list of twelve measures and the rules were written after an independent critique of the design and before any run.
Known before registration, and so not evidence from this search:

- The swap-set, role-transfer and circuit reads of November (`reports/archive/2026-11-25-pause.md`,
  `reports/2026-12-12-consolidated-results.md`, Appendix A). The role-transfer numbers there came from one sample of
  1,000 neurons shared by every seed, with a median of 0.026 against a mean of 0.149, so they carry less than "all
  three seeds" suggests.
- On Qwen2.5-0.5B the method's keep-frequency ranking is ahead of top-k's on IOI in three seeds and behind on MCQA.
  On the four Qwen3 models the only IOI number is the logit difference kept, which is mixed.
- The critique's own estimate: about three in four that no measure shows an advantage beyond lower KL and fewer
  neurons.

### 2026-12-15, cards for round 1 (written before any of the three has run)

Common to the three: Qwen3-0.6B, seed 42, the discovery split; conditions `method@64`, `topk@64`, `cutoff@64`,
`method@128`, `topk@128`, `cutoff@128`, `method=topk@128`, `method=cutoff@128`, `shuffled@128`, and `m2@128` and
`band@128` if their checkpoints exist; confirmatory contrasts are `method=topk@128` less `topk@128` and
`method=cutoff@128` less `cutoff@128`; equal-count contrasts are descriptive. The noise floor is `topk@128` against
`m2@128` where M2 has a checkpoint, else stated as missing.

**C2, effect of one kept firing** (`measures/c2_firing_effect.py`). Supporting, not a measure of interpretability.
- 2,048 tokens (context, position) drawn uniformly from the scoring rows, one per context, the same tokens for every
  condition. In each condition one firing kept at that token is drawn uniformly, switched off
  (`passes.switch_off`, one firing per context in a batch), and the effect is the KL from the unedited sparse pass to
  the edited one, summed over that position and the later ones. Recorded per firing: layer, unit, magnitude in the
  layer's scale, the token's kept count, the effect at the firing's own position alone, and the same firing switched
  off in the unmodified model.
- Repeated with the firing set to the neuron's value at another token of the batch in place of its mean.
- Reported: median and mean effect; the share of firings under the floor, where the floor is the 10th percentile of
  `topk@128` on discovery (a number carried unchanged to confirmation); all three also with each firing weighted by
  its token's count; by layer third.
- Interval: bootstrap over tokens, paired across conditions by token.
- Smallest difference that matters: 10% of top-k's median, and above the top-k against M2 difference.
- Predicted: method above top-k and above the cut-off at equal KL (fewer firings carrying the same function).
- Gate: `shuffled@128` has a lower median effect than `method@128`.
- Would refute a win: the difference is gone within layers, or it is only the token mix (the method's firings sit on
  tokens where any firing costs more: compare within the token's count decile).

**C3, coverage of a unit's causal role by where an arm keeps it** (`measures/c3_coverage.py`). Eligible.
- For each unit of the pool, on 16 scoring contexts where the unit fires in the unmodified model: the unit is ablated
  everywhere in the unmodified model (its activations on its side of the mean set to the mean), giving the per-token
  KL to the clean pass summed, E_all. Restored where the condition keeps the unit (the keep pattern of the
  condition's own sparse pass on the same tokens): recovery = 1 - E / E_all. Restored everywhere else: inverse.
  Score = min(recovery, 1 - inverse), 0 if the condition keeps the unit on more than half the positions.
- Beside it, the same score for three reference patterns with the same number of kept positions for that unit: the
  positions of its largest deviations in the unmodified model; random positions; and its smallest deviations.
- Units with E_all under 1e-6 nats a token are left out and counted.
- Reported with every registered estimate; the difference from the largest-deviation reference; by keep-rate decile.
- Smallest difference that matters: 0.03, and above the top-k against M2 difference.
- Predicted: method above top-k; level with the cut-off.
- Gate: random positions score below the condition's pattern, smallest deviations lowest.
- Would refute a win: it vanishes at matched keep rate (the method only keeps these units more often), or the
  largest-deviation reference does as well (then it is thresholding, which the cut-off shares).

**C7, coherence of a unit's output, weighted by usage** (`measures/c7_output_coherence.py`). Eligible.
- Belongs to the neuron, so one value per unit whatever the arm: (a) logit-lens concentration: the unit's output
  vector (its row of the output projection, signed by the unit's side) through the final normalisation's scale and the
  unembedding; the share of the squared, mean-centred logit vector carried by its 25 largest entries in absolute
  value; (b) the Arad output score in the unmodified model: on the prompt "In my experience,", the unit set to ten
  times its 99th-percentile deviation at the last position; the gain in (1 - rank / vocabulary) x probability of the
  unit's top logit-lens token.
- An arm's score is the mean over the units it uses: every registered estimate, and the one with fixed layer weights
  carries the reading (output-type neurons sit in late layers, and the method's count is set on the total over layers).
- Smallest difference that matters: 5% of top-k's value, and above the top-k against M2 difference.
- Predicted: method above top-k with usage weights; level once layers are fixed; level with the cut-off.
- Gate: `shuffled@128` is not above `method@128`; a random set of units scores below the units any arm uses.
- Would refute a win: it is the layer mix (gone with fixed layer weights), or it rests on the top 1% of units by usage.

### 2026-12-16, task circuits dropped (the lead author's decision, after C10's result on Qwen3-0.6B)

C10 (MIB keep-frequency ranking) was run on Qwen3-0.6B with the method, top-k and the tracked cut-off at 64 and 128 a
layer, three seeds (`runs/circuits-qwen3-0.6b/`). CMD, lower is better, seeds 42, 0, 1:

| Task | Neurons a layer | Method | Top-k | Tracked cut-off |
|---|---|---|---|---|
| IOI | 64 | 0.154, 0.140, 0.143 | 0.121, 0.135, 0.128 | 0.122, 0.130, 0.115 |
| IOI | 128 | 0.147, 0.140, 0.159 | 0.142, 0.150, 0.156 | 0.144, 0.153, 0.143 |
| MCQA | 64 | 0.596, 0.657, 0.670 | 0.619, 0.550, 0.596 | 0.571, 0.524, 0.561 |
| MCQA | 128 | 0.466, 0.571, 0.492 | 0.529, 0.552, 0.459 | 0.489, 0.451, 0.489 |

The method is behind both baselines on IOI at 64 in every seed and level at 128; the lead on IOI seen on Qwen2.5-0.5B
does not carry over. On this result the lead author dropped the task-circuit measures: C10 is not run on Qwen3-1.7B,
and C4 (circuit size inside the sparse model, on the same two tasks) is not run. Both stay in the final table with
this note. The search goes on with the output-centric measures (C2, C3, C7, C8, C9, C11) and the judged input-side
score that the fallback rests on (C5, with C6 as its check). This decision was made after C10's result and before any
result of C4.
