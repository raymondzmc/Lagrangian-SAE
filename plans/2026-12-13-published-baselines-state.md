# Decisions of 15 Dec 2026 (lead author), late evening: the main table

- The main table is **six arms x three seeds x four budgets on each of four models: 72 runs a model, 288 in all**
  (Top-k Only and Percentile Band get seeds 0 and 1). Searches and ablations are apart from it.
- **One recipe on all four models** (the large models' stable recipe; `published.main_table`, `configs/main-table/`):
  Qwen3-0.6B's and Qwen3-1.7B's 72 runs each are made again in it. Their earlier runs stay as the record their
  ablations and rate searches were made in; the report's small-model tables are of those earlier runs until the new
  ones are back, and `scripts/published_tables.py` still reads the earlier names.
- **All 288 are made on the co-author's cluster** (`LSAE_PLAN=final`, 294 runs with the rate check last) and stored
  one way: `runs/<run>/` with its checkpoint in the private dataset `lsae-cluster`, the cell of each run in
  `configs/main-table/MANIFEST.json`, loaded by `scripts/load_saved.py`. Fir's jobs were cancelled at the lead
  author's word. The checkpoints on the laptop are kept and are not on Hugging Face.
- Still to do when the runs are back: point the tables at the new names, regenerate the report, the Qwen3-14B
  section, the rate check, and the audit's wording points (the lead over Tracked Cut-off at 256 a layer on
  Qwen3-8B is 1.3%: a tie).

---

# Decisions of 15 Dec 2026 (lead author), evening

- **M1, R1 and the percentile-band mask with our trained correction (M3 (C)) are removed from the results
  completely**: no row, note or sentence in the report. Their runs' records stay in `runs/`.
- **Names for the paper**: Lagrangian Mask (the method), Tracked Cut-off, Top-k Only, Top-k + Correction, Top-k +
  Rank-1 Correction (M2), Percentile Band (M3 (P)); each with its citation in the report's names table.
- **Qwen3-14B's baselines are not run here**: the queued jobs were cancelled; the co-authors run what remains.
  The code, the 24 configs (`configs/published-baselines-il14`) and the passed full-size check are in the repository.
- **Saved models**: every reported run whose checkpoint was not collected is run again on Fir under a `-ck` name
  (`scripts/derive_saved.py`, `configs/saved-models/`, each with its first run in `SOURCES.json`), and the
  checkpoints that existed only on Fir are copied to the laptop. Qwen3-14B's 36 reported runs are not covered.
- **A settings audit** led to one added check: Qwen3-8B's three main arms at 1e-5 and 1e-4 (`configs/last-chance`).

---

# Decisions of 15 Dec 2026 (lead author), later the same day

- **R1 is set aside** (released cross-layer transcoders): out of the results. No table or summary of the report has
  its rows; one note says it was scored and why it is left out. Its scorings stay in `runs/published-clt-*`;
  `scripts/published_tables.py --with-r1` shows them.
- **Qwen3-14B is run** (asked 15 Dec): M2 on three seeds, M3 (C), M3 (P) and top-k alone on seed 42, at the four
  budgets (24 runs, no M1, no R1). Full-size check passed on an 80 GB H100 (peak 67.9 GB); the unmodified model is
  scored; the 24 runs were submitted on Fir at 22:07 UTC in ten one-GPU jobs. Still to do when they end: fetch,
  digests, postmortems, index lines, tables (`--test il14`) and the report's section.
- The tables now read the cluster's record where a run of the method was made twice under one name (two cells on
  Qwen3-8B, two on Qwen3-14B), as the report's main table does: Qwen3-8B's method means are 0.6440 at 64 a layer
  and 0.5416 at 128 (were 0.6435 and 0.5404).

---

# Decision of 15 Dec 2026 (lead author): M1 is set aside

M1 (top-k with every weight of the model trained) retrains the model, so it is out of the results: no table of the
report has its rows, and one note in the report says it was run and why it is left out. Its runs and records stay in
`runs/`; `scripts/published_tables.py --with-m1` shows the tables with it. What follows below is the state as it was
before that decision.

---

# Published baselines on Qwen3-1.7B and Qwen3-8B: state (15 Dec 2026, 04:35 UTC): done

Asked by the lead author on 14 Dec: the same baselines on Qwen3-1.7B and Qwen3-8B, on the Alliance clusters, until
every row is finished; the multi-GPU run must behave as a single GPU does. Report: the section "Published
baselines on Qwen3-1.7B and Qwen3-8B" of `reports/2026-12-12-consolidated-results.md`.

## Where it stands

- All 77 runs are finished, scored on the benchmarks, fetched, and have a digest, a postmortem and an index line:
  36 a model (M2 and M1 on three seeds at the four budgets, M3 (P), M3 (C) and top-k alone on seed 42) and five
  reruns of M1 on Qwen3-1.7B at 3e-6. R1 is scored on Qwen3-1.7B-Base; none is released for Qwen3-8B. Fir's queue
  is empty; nothing was spent (cluster time).
- **A baseline is below the method on Qwen3-8B**: M1 at 128 and 256 a layer, all three seeds (0.5282 against 0.5404;
  0.4158 against 0.4539). The method is lower at 32 and 64 there, and lower than every baseline at every budget and
  seed on Qwen3-1.7B.
- M1 on Qwen3-1.7B: four of twelve runs collapsed at 1e-5 (rule fixed before the rest finished); their reruns at
  3e-6 did not. M2 is within 1.2% of top-k + trained correction on both models. M3 (C) is 22% to 33% above it.
- Multi-GPU: with `optim.clip: placement_free` a run spread over four cards is identical to the one-card run in
  every update and every score (`scripts/check_spread.py`; `runs/il17-topk-distil-*-check-on1-*` and `-on4-*` on Fir).

## Open, for the lead author

1. What the Qwen3-8B result means for the paper: M1 changes the model's weights and trains 6.8 times the numbers,
   so it is a different kind of arm, but at 128 and 256 it is the lowest KL and ahead on MMLU.
2. Whether M1 at 3e-6 should be run on every Qwen3-1.7B cell (only the collapsed seeds have it), and whether the
   method deserves the same look at Qwen3-8B's larger budgets (its rate there was never tuned at 128 and 256).
3. Results on Fir's scratch are purged after 60 days; everything but the checkpoints is on the laptop.
4. Nothing is pushed.

---

# Published baselines: state (14 Dec 2026, 05:10 UTC): done

Brief: `2026-12-13-published-baselines.md` (the 17:35 PT revision). Goal set by the lead author on 13 Dec: run the
plan to the end of stage E, so that the full Qwen3-0.6B results exist. Report: the section "Published baselines on
Qwen3-0.6B" of `reports/2026-12-12-consolidated-results.md`.

## Where it stands

- Every stage is finished: 32 runs of the plan (M3 (P) 4, M2 12, M1 12 with stage E's 4, M3 (C) 4), R1 without
  and with a leading BOS, and three additions without training (top-k alone with its checkpoint at the four
  budgets, M3 (P) at the Goodfire report's three bands, R1's error-term check in single precision). Each run has
  its benchmark scores, digest, postmortem and index line.
- Test KL, 32 / 64 / 128 / 256 a layer: the method 0.4557 / 0.3632 / 0.2856 / 0.2252; top-k + trained correction
  0.5455 / 0.4310 / 0.3317 / 0.2539; M2 0.5437 / 0.4333 / 0.3306 / 0.2544; M1 0.5857 / 0.4459 / 0.3331 / 0.2443
  (three seeds each); M3 (C) 0.6121 / 0.4779 / 0.3859 / 0.2927 and M3 (P) 5.43 / 4.75 / 3.44 / 1.73 (seed 42, each
  layer at K); R1 3.44 nats (5.20 with BOS) on its own checkpoint. No baseline is below the method in any seed.
- Stage E: M1 was close (24.7% above the method at 64 on seed 42), so its seeds 0 and 1 at 32 and 256 ran; M3 (C)
  was not (34% and 37% above), so it has seed 42 only. No M1 run diverged by the brief's test.
- No machine is listed. Credit $181.39 of $199.80: $18.41 spent, cap $40.

## Open, for the lead author

1. Which baselines go to Qwen3-1.7B and the larger models (the report has one line on each). M1 needs 31 GB on
   Qwen3-0.6B and would not fit one 80 GB card on Qwen3-8B as built.
2. M3 is scored two ways (each layer at K, and the total at K as every other threshold arm is); which goes in the
   paper. They differ by 1% to 5%.
3. M2's row rests on our reading of a term the source gives no formula for; a third reading exists and was not run.
4. The settings table is in the report, ready for the paper's appendix; nothing was added to the paper.
5. Nothing is pushed: the commits are on `rewrite/pipeline` locally.

## Rules in force that differ from the skill

- No approvals inside the $40 cap; no tuning of any baseline; no run on a model larger than Qwen3-0.6B.
- One postmortem per run, as the skill says; baselines are not changed after one.

## Appendix A.1 of Shabalin and Piotrowski on the rank-1 term (read 14 Dec, arXiv 2610.24521v1, HTML)

> "recon+skip+rank1 adds a per-neuron rank-1 contribution gated on the (sign-split) activation, with positive and
> negative-activation regimes receiving independent rank-1 vectors."

> "Optimization uses Muon [Liu et al., 2025] for 2D weight matrices and Adam for 1D parameters (biases and
> per-neuron rank-1 vectors)."

Figure 3(a): "Rank-1: above plus a per-neuron rank-1 contribution gated on activation." Section 2.1: "treat each
neuron as two features — one per sign of a_i". The paper gives no formula and no initialisation for the term. The
phrase "one-dimensional parameters" is not in it; the wording is "1D parameters".

**Reading chosen: reading 1, labelled "our reading of the rank-1 form".** Reason: the paper calls the rank-1 vectors
1D parameters trained with Adam, apart from the 2D matrices trained with Muon. Reading 2's vectors, one of size
d_model per neuron, form a matrix of d_mlp by d_model, which that sentence would have put with the matrices. So for
each layer and each sign there is a vector p of size d_mlp and a vector q of size d_model, and the layer's output
gains (sum of p_i over the kept neurons of that sign) times q. The sign is that of the neuron value a_i, as in the
paper's section 2.1.

A third reading fits the wording as well and is not one of the brief's two, so it is not run: one trained gain per
neuron and sign on the neuron's own output direction (a vector of size d_mlp per sign).

**One departure from the brief, forced.** The brief says the rank-1 parameters start at zero. With p and q both at
zero the term's gradient is exactly zero for both (each one's gradient is proportional to the other), so the term
would never train and the arm would be top-k + trained correction run again. q starts at zero and p at the usual
start of a low-rank term's first factor (uniform within 1/sqrt(d_mlp), as in LoRA), drawn from the run's seed. The
term is still exactly zero at the start, so the arm starts identical to the arm it extends, which is the reason the
brief gives for zero.

## Scoring at exactly K: what the existing routine does

The brief says `eval_matched` brings each layer's mean count to K. It does not: it multiplies every threshold of
the mask by one common factor until the total over the 28 layers is 28 K on the 400 validation contexts; a layer's
own count is left free (`evaluation/mask.py`, `solve_mask_scale`). The method and both cut-off arms were scored
that way.

For M3 the brief asks for one factor per layer. Both are computed for M3 and labelled: "each layer at K" (the
brief's rule for this arm, the headline and what the benchmarks are scored at) and "total at K" (the routine every
other threshold arm is scored by). An M3 arm counts as close if either number is.

## Other choices the sources leave open

- M1, "top-k alone" at its start: the Goodfire report zeroes dropped neurons, so M1 starts as top-k by |a| with
  zero fill. The paper's own top-k alone row (2.63 at 64) sets dropped neurons to their mean; the two differ, and
  M1's starting KL is reported.
- M1's optimiser: Adam with the fused step, which is AdamW at weight decay 0. The input and output embeddings are
  separate parameters in the library's copy of the model and both are trained.
- M3's percentile: with n calibration tokens and kept share f, round(f n / 2) values lie beyond each edge; an edge
  is halfway between two neighbouring calibration values. A value on an edge or inside the band is ablated.
- Health numbers: "validation KL at the start and at the end" is read from the probe batch (the 8 held-out
  contexts every run measures at step 0 and at its last step), because the existing runs' logs have no other
  validation number before training.

## Predictions, written before stage A (seed 42, test KL at exactly K, unless said)

For reference, three-seed means at 32 / 64 / 128 / 256: top-k + trained correction 0.5455 / 0.4310 / 0.3317 /
0.2539; the method 0.4557 / 0.3632 / 0.2856 / 0.2252.

1. **M2** is within 2% of top-k + trained correction at every budget on the three-seed mean, which is inside the
   three-seed noise line (2.9%). The method's lead over it is its lead over top-k + trained correction.
2. **M3 (P)** at 64 a layer is between 1.2 and 2.2 nats (my point guess 1.6), below top-k alone (2.63) and above
   the earlier mask alone (0.99), because its bands were never trained and a band symmetric in percentile spends
   half its budget on the side of a skewed neuron that carries little. Its count before rescaling is above K.
3. **M3 (C)** at 64 a layer is between 0.42 and 0.47 (point guess 0.44): worse than the fixed cut-off (0.4037) and
   the method at every budget, about where top-k + trained correction is. Close by the brief's rule: more likely
   than not (about 65%).
4. **R1** is 3 to 9 nats on its own checkpoint with top-1 agreement under 30% and benchmark accuracy near chance.
   On unmodified inputs its unexplained variance is near the model card's 23%.
5. **M1** starts above 4 nats at 64 a layer and ends at about 0.75 (0.5 to 1.1), above top-k + trained correction:
   a masked MLP has no linear path round its kept neurons, which the correction's bypass gives the other arms.
   Below the method at any budget: about one chance in five. Still improving at its last step.

The lead author's predictions are in section 7 of the brief.
