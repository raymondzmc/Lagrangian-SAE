"""The registered search for a measure of interpretability on which the arms differ
(``plans/2026-12-15-interpretability-search.md``). Shared by every measure:

- ``passes``: an arm's sparse model run with an edit to chosen firings, the unmodified model the same way, per-token KL.
- ``assets``: which run is which arm; an arm loaded at exactly its count; the method scaled to a baseline's KL.
- ``pool``: every unit's usage in every arm, the pool of units scored in all of them, and their weights.
- ``stats``: the registered estimates and the paired bootstrap over units.
- ``measures/<id>.py``: one measure each, ``run(ctx) -> dict``.

A unit is (layer, neuron, sign): the neuron's firings on one side of its mean.
"""
