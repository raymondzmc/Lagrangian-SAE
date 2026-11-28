# Postmortem: il06-topk-rcorr-cont-K1792-s42

Sections 1 to 6 were written from `digest.md` and `scripts/logq.py` before this run's test KL was read. (o) is observed, (i) is inferred. "digest c" means section c of this run's digest; a logq citation gives the metric and step.

## 1. Health

- (o) Count exact. No non-finite value, no spike window.
- (o) Final slope -2.0% over the last 20% of tokens: **under-trained** by the rule, at a constant rate of 1e-5.
- (o) Validation 2.2% below training.

## 2. Timeline

- (o) No restart damage: the probe KL starts at the finished baseline's 0.422 and falls monotonically (0.420 at step 800, 0.394 at 2,700, 0.385 at 5,000) [probe validation_kl].

## 3. Comparison

- (o) **0.3996 at exactly K after 80,000 contexts in all** (40,000 on the first run's schedule, 40,000 at its floor rate). The baseline trained on 80,000 contexts on one schedule is at 0.3978: the same, within 0.5%.
- (o) 7.2% below the run it started from (0.4304).

## 4. Predictions

- Probe KL at step 0 equals the finished baseline's and never rises above it by more than 3%: **confirmed**.
- Ends below 0.4304; the one-schedule run at 80,000 contexts is at 0.3978: **confirmed** (0.3996).

## 5. Where the gap comes from

- (o) By token: 0.338 after frequent tokens, 0.429 after rare [logq, step 5000].

## 6. Surprises

- (o) **Continuing at the floor rate is as good as having planned the longer run from the start.** This is the warm start that round 2's was not, and it gives warm-started candidates a fair baseline.

## 7. Verdict

- **baseline.** Test KL 0.3984 after 80,000 contexts in all (the one-schedule run at 80,000 contexts: 0.3956). The baseline of the warm-start runs.
