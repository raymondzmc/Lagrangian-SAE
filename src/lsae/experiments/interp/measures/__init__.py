"""One module per measure of the registered list. The contract:

    def run(ctx: lsae.experiments.interp.context.Context) -> dict

- Read the arms of a seed with ``ctx.arms(seed)``: a dict of ``assets.Arm`` by condition key (``method@128``,
  ``topk@128``, ``cutoff@128``, ``method=topk@128``, ``shuffled@128``, and ``m2@128`` / ``band@128`` where a checkpoint
  exists). Call ``arm.ready()`` every time before running an arm: several conditions share one loaded mask, and
  ``ready`` puts that condition's scales on it.
- Run a sparse model with ``passes.sparse_pass(arm.ready(), tokens, edit=..., record=...)`` and the unmodified model
  with ``passes.original_pass(ctx.model, tokens, ...)``. Never build a masked pass by hand: the rank-1 arm's correction
  reads what the pass kept.
- Text comes from ``ctx.rows("explain")`` and ``ctx.rows("score")`` (and ``"usage"``); ``pool.batches`` cuts it into
  token batches. Positions before ``arm.first`` are not scored.
- A per-unit score is one number per draw of ``ctx.pool["units"]`` ([n, 3]: layer, neuron, sign) per condition, ``nan``
  where the arm gives none. Summarise it with ``stats.estimates`` and compare two conditions with ``stats.paired``,
  with ``ctx.unit_usage(seed, key)`` as each arm's usage and ``ctx.pool["q"]`` as the draw probabilities.
- Under ``ctx.quick`` the text is 16 contexts and the pool 4 draws a layer: the module must run end to end on that.
- Return a dict of plain numbers (it becomes ``<name>.json``). Put raw per-unit or per-firing arrays under the key
  ``"arrays"`` (a dict of numpy arrays; it becomes ``<name>.npz``) so that a reader can recompute every number.
"""
