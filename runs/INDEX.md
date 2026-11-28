# Run index

One line per run of the improvement loop, appended after its postmortem (`scripts/digest.py index`).
Validation KL is at exactly K on validation rows; the difference is against the tuned baseline named in the
run's hypothesis.md (negative: this run is lower).

| run | parent | change | validation KL at K (nats) | against tuned baseline | verdict | postmortem |
|---|---|---|---|---|---|---|
| il06-topk-rcorr-K868-s42 | nq06-topk-uniform+rcorr-lr0.0001-K868-s42 | the tuned baseline of 26 Nov run again with the probe on; nothing else changes | 0.557 | is the baseline | baseline | [postmortem](il06-topk-rcorr-K868-s42/postmortem.md) |
| il06-topk-rcorr-K4312-s42 | nq06-topk-uniform+rcorr-lr0.0001-K4312-s42 | the tuned baseline of 26 Nov run again with the probe on; nothing else changes | 0.309 | is the baseline | baseline | [postmortem](il06-topk-rcorr-K4312-s42/postmortem.md) |
| il06-topk-rcorr-K25816-s42 | nq06-topk-uniform+rcorr-lr1e-05-K25816-s42 | the tuned baseline of 26 Nov run again with the probe on; nothing else changes | 0.0875 | is the baseline | baseline | [postmortem](il06-topk-rcorr-K25816-s42/postmortem.md) |
| il06-mask-K868-s42 | nq06-M-dual-K868-s42 | the mask alone of 26 Nov run again with the probe on; nothing else changes | 1.44 | +158.6% | reference | [postmortem](il06-mask-K868-s42/postmortem.md) |
| il06-mask-K4312-s42 | nq06-M-dual-K4312-s42 | the mask alone of 26 Nov run again with the probe on; nothing else changes | 0.611 | +97.5% | reference | [postmortem](il06-mask-K4312-s42/postmortem.md) |
| il06-mask-K25816-s42 | nq06-M-dual-lr0.01-K25816-s42 | the mask alone of 26 Nov run again with the probe on; nothing else changes | 0.0793 | -9.5% | reference | [postmortem](il06-mask-K25816-s42/postmortem.md) |
| il06-joint-K868-s42 | nq06-M-dual+rcorr-joint-K868-s42 | the joint arm of 26 Nov run again with the probe on; nothing else changes | 0.473 | -15.2% | reference | [postmortem](il06-joint-K868-s42/postmortem.md) |
| il06-joint-K4312-s42 | nq06-M-dual+rcorr-joint-K4312-s42 | the joint arm of 26 Nov run again with the probe on; nothing else changes | 0.297 | -4.0% | reference | [postmortem](il06-joint-K4312-s42/postmortem.md) |
| il06-joint-K25816-s42 | nq06-M-dual+rcorr-joint-K25816-s42 | the joint arm of 26 Nov run again with the probe on; nothing else changes | 0.0632 | -27.8% | reference | [postmortem](il06-joint-K25816-s42/postmortem.md) |
| il06-none-rcorr-K0-s42 | il06-topk-rcorr-K4312-s42 | no neuron is kept in any layer (every neuron at its mean); the correction trains as in the baseline | 1.56 | +404.4% | discard | [postmortem](il06-none-rcorr-K0-s42/postmortem.md) |
| il06-topk-remix-K4312-s42 | il06-topk-rcorr-K4312-s42 | the correction has no bypass from the MLP's input: re-mixing matrix and offset only | 0.334 | +8.0% | discard | [postmortem](il06-topk-remix-K4312-s42/postmortem.md) |
| il06-joint-remix-K4312-s42 | il06-joint-K4312-s42 | the correction has no bypass from the MLP's input: re-mixing matrix and offset only | 0.321 | -3.9% | discard | [postmortem](il06-joint-remix-K4312-s42/postmortem.md) |
| il06-topk-maskalloc-rcorr-K4312-s42 | il06-topk-rcorr-K4312-s42 | K is split across layers as the mask-alone run of 26 Nov split it (nq06-M-dual-K4312-s42), in place of 154 a layer; inside a layer the largest magnitudes are kept as before | 0.312 | +0.8% | discard | [postmortem](il06-topk-maskalloc-rcorr-K4312-s42/postmortem.md) |
| il06-topk-jointalloc-rcorr-K4312-s42 | il06-topk-rcorr-K4312-s42 | K is split across layers as the joint run of 26 Nov split it (nq06-M-dual+rcorr-joint-K4312-s42), in place of 154 a layer; inside a layer the largest magnitudes are kept as before | 0.302 | -2.3% | discard | [postmortem](il06-topk-jointalloc-rcorr-K4312-s42/postmortem.md) |
| il06-maskfrozen-rcorr-K4312-s42 | il06-topk-rcorr-K4312-s42 | the selection is the finished mask-alone run's thresholds, fixed, in place of uniform top-k; the correction trains as in the baseline | 0.314 | +1.4% | discard | [postmortem](il06-maskfrozen-rcorr-K4312-s42/postmortem.md) |
| il06-random-rcorr-K4312-s42 | il06-topk-rcorr-K4312-s42 | the 154 neurons kept in each layer are drawn at random per token in place of the 154 largest; the correction trains as in the baseline | 1.45 | +368.3% | discard | [postmortem](il06-random-rcorr-K4312-s42/postmortem.md) |
