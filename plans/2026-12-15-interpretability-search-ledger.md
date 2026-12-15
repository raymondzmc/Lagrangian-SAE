# Interpretability search: ledger

One entry per measure per stage, newest last. Rules are in `2026-12-15-interpretability-search.md`.

## State

| Id | Card | Discovery | Sceptic | Confirmation |
|---|---|---|---|---|
| C1 | not written | — | — | descriptive |
| C2 | not written | — | — | supporting |
| C3 | not written | — | — | — |
| C4 | not written | — | — | — |
| C5 | not written | — | — | — |
| C6 | not written | — | — | check |
| C7 | not written | — | — | — |
| C8 | not written | — | — | — |
| C9 | not written | — | — | — |
| C10 | not written | — | — | descriptive |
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
