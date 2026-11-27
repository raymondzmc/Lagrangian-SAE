# Run index

One line per run of the improvement loop, appended after its postmortem (`scripts/digest.py index`).
Validation KL is at exactly K on validation rows; the difference is against the tuned baseline named in the
run's hypothesis.md (negative: this run is lower).

| run | parent | change | validation KL at K (nats) | against tuned baseline | verdict | postmortem |
|---|---|---|---|---|---|---|
