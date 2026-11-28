# Postmortem: il06-scaled-split-cont-lr0.001-K1792-s42

Sections 1 to 6 were written from `digest.md` and `scripts/logq.py` before this run's test KL was read. (o) is observed, (i) is inferred. "digest c" means section c of this run's digest; a logq citation gives the metric and step.

## 1. Health

- (o) Count exactly K at every token (1,792). No non-finite value, no spike window.
- (o) Final slope -3.3% over the last 20% of tokens: **under-trained**.
- (o) Validation about 2% below training.

## 2. Timeline

- (o) The scales are still moving late (90% of their movement at step 4,250); the probe KL falls from 0.422 to 0.360 without rising.

## 3. Comparison

- (o) **0.3762 at exactly K after 80,000 contexts in all: 5.9% below the continued baseline (0.3996), above the 4.3% line; 2.5% below D2 from the same start (0.3859), not distinguishable.**
- (o) Beside the one-schedule runs at 80,000 contexts: the baseline is at 0.3978 and the old joint arm at 0.3394. This run is 5.4% below the first and 10.9% above the second.

## 4. Predictions

- At step 0 identical to the continued baseline: **confirmed**.
- D1 adds to D2, at least 4.3% below it: **not met** (2.5%).
- The scales do harm again, with the share inside own-count top-k under 0.9: **refuted**: no harm here (share 0.902).
- The lower rate is the safer one: the two rates end within 0.1% of each other.

## 5. Where the gap comes from

- (o) By layer: 20 to 166 a layer. By token: 0.317 after frequent tokens, 0.398 after rare [logq, step 5000]; against the continued baseline 0.338 and 0.429.

## 6. Surprises

- (o) **Candidate D1 as the amendment words it works, modestly:** with the multiplier kept and the split learned, a scale per neuron no longer does harm (the scales move by 0.079 in log units), and scales and split together are 5.9% below the baseline at matched tokens. But the count is the same at every token, and that form stays 11% behind the old joint arm, whose count varies by token.
- (o) Round 2's fixed-split scale did harm at rates 0.01 and above; here the rates are 0.001 and 0.003 and the multiplier is present. Which of the two differences removes the harm is not separated.

## 7. Verdict

- **discard.** Test KL 0.3740 after 80,000 contexts in all: 6.1% below the continued baseline (0.3984) at matched tokens; final slopes -3.3% (this run), -2.0% (continued baseline). Candidate D1 as the amendment words it is a real gain over the baseline (above the 4.3% line) and far from 15%; the old joint arm at 80,000 contexts is at 0.3394 on validation, 10% lower still. Discarded as the route to done; recorded as the best form with the same count at every token.
