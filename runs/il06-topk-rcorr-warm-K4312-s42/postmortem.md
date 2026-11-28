# Postmortem: il06-topk-rcorr-warm-K4312-s42

Sections 1 to 6 were written from `digest.md` and `scripts/logq.py` before this run's test KL was read. (o) is observed, (i) is inferred. "digest c" means section c of this run's digest; a logq citation gives the metric and step.

## 1. Health

- (o) Count exact. No non-finite value; 8 spike windows.
- (o) Final slope -1.16% over the last 10% of steps: **under-trained** by the rule.
- (o) Validation 2.5% below training (a second pass in a new order).

## 2. Timeline

- (o) The restart undoes the finished correction's quality at once: probe KL 0.294 at step 0, 0.394 at step 220, 0.403 at step 1,450, back to 0.299 at step 5,000 [probe validation_kl].

## 3. Comparison

- (o) **0.315 at exactly K against 0.309 for the run it started from: 1.8% higher** after 5,000 more steps [digest d].
- (o) Against the 10,000-step run, which read the same number of tokens on one schedule: 0.315 against 0.285, 10.5% higher.

## 4. Predictions

- KL at step 0 equals the finished baseline's: **confirmed** (0.294).
- Worse for the first 1,000 steps, then better: the first is **confirmed**; it never gets better than its start.
- Ends below 0.309, about as low as the 10,000-step run: **refuted** (0.315).

## 5. Where the gap comes from

- (o) The re-mixing matrix ends further from the identity than in any other run (27.6) [review table].

## 6. Surprises

- (o) **A warm start under this schedule is worth nothing:** warming up again to the full rate throws away what the first run's decay had gained, and a second cosine brings it back to the same place. A warm-started candidate needs another schedule (a low constant rate, or a short one) to be a fair test of lead a.

## 7. Verdict

- **reference.** Test KL 0.3116, 1.5% above the run it started from. A reference: a warm start that warms the rate up again gains nothing. Next: if lead a or D1 is run from the trained baseline, it needs a schedule that does not restart at the full rate, and the baseline gets the same.
