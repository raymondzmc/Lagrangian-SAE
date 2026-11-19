# Statements for the submission

Drafts of 19 Nov 2026 for the ICML 2027 submission checklist. The call for papers was not posted when these were
written; check the required headings and lengths when it is.

## Impact statement

This paper studies how to keep a small, fixed number of a language model's own MLP neurons active per token while
changing as little as possible of what the model computes. Its intended use is interpretability: a sparse set of the
model's own units that preserves its behaviour is easier to inspect than the full model, and a faithful circuit at
a few percent of neurons (section 6) is a tool for understanding how a model performs a task. We do not claim that
the masks are more interpretable than other bases, and we do not claim or measure any gain in inference speed.

The methods work on models whose weights are already public and change none of those weights. They do not make a
model more capable, and we see no direct route from them to misuse beyond what access to the models already allows.
Like any interpretability method, a sparse mask can mislead if its account of a behaviour is taken as complete; we
report how much of the model's output each mask preserves (KL, faithfulness) so that readers can judge how much is
left out. The re-initialised-model control in section 6 addresses one way a trained mask could mislead, by
constructing a mechanism the model does not use.

## Compute statement

All experiments ran on rented single NVIDIA RTX 4090 GPUs (24 GB), one run per GPU, billed by the second. The
experiments reported in this paper (sections 3, 4 and 6, and the neuron-basis controls) used 82 machines and about
137 machine-hours, including set-up, scoring and idle time between runs; the earlier experiments behind section 5
(dictionaries, transcoders and budget attainment) used about 530 more. One learned-mask run takes about 15 minutes on
GPT-2 small, 25 minutes on Qwen2.5-0.5B and 30 minutes on Qwen2.5-1.5B (5,000 steps of 4 contexts of 256 tokens; 8
contexts do not fit a 24 GB card); scoring an untrained mask at a matched count takes 2 to 5 minutes. The total
rental cost of the project was about 350 US dollars. **[cluster]** Gemma-2-2B runs on the co-authors' cluster; their
hours to be added.

Every run has a configuration file, a checkpoint and a record of the commit it ran from; every table and figure is
generated from those records by a script in the code archive.
