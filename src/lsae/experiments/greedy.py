"""Greedy allocation of a per-layer top-k budget across layers, without training (TEAL style; plan of 2026-11-17).

Start from an allocation; at each iteration, for every layer, measure the cost of giving it ``move`` fewer and
``move`` more neurons; propose taking ``move`` from the layer that loses least and giving it to the layer that gains
most; keep the proposal only if the cost of the whole new allocation is lower. Stop at the first proposal that does
not help, when no move stays inside ``[1, n_max]``, or after ``max_iterations``. The total never changes.
"""

from collections.abc import Callable


def greedy_allocation(cost: Callable[[list[int]], float], start: list[int], move: int, n_max: int,
                      max_iterations: int, on_iteration: Callable[[int], None] | None = None) -> tuple[list[int], list[dict]]:
    """``on_iteration(i)`` is called before iteration i's costs are measured (to change the batch they are measured on)."""
    allocation = list(start)
    history = []
    for iteration in range(max_iterations):
        if on_iteration is not None:
            on_iteration(iteration)
        base = cost(allocation)
        losses, gains = {}, {}
        for layer, k in enumerate(allocation):
            if k - move >= 1:
                losses[layer] = cost(allocation[:layer] + [k - move] + allocation[layer + 1:]) - base
            if k + move <= n_max:
                gains[layer] = base - cost(allocation[:layer] + [k + move] + allocation[layer + 1:])
        pairs = [(losses[d] - gains[r], d, r) for d in losses for r in gains if d != r]
        if not pairs:
            history.append({"donor": None, "receiver": None, "cost_before": base, "cost_after": base, "accepted": False})
            break
        _, donor, receiver = min(pairs)
        proposal = list(allocation)
        proposal[donor] -= move
        proposal[receiver] += move
        after = cost(proposal)
        accepted = after < base
        history.append({"donor": donor, "receiver": receiver, "cost_before": base, "cost_after": after, "accepted": accepted})
        if not accepted:
            break
        allocation = proposal
    return allocation, history
