"""Muon for matrices and Adam for the rest (fixed-KL task of 3 Dec, step 4).

Shabalin and Piotrowski (arXiv 2610.24521, appendix A.1) train their correction with Muon for 2-D weights and Adam
for 1-D ones, citing Liu et al. 2025 ("Muon is scalable for LLM training"). Their exact settings are not given; this
follows Liu et al.: Nesterov momentum 0.95 on the gradient, the momentum orthogonalised by five Newton-Schulz steps
(Jordan's quintic coefficients, in bfloat16), and the result scaled by 0.2 * sqrt(max(rows, columns)) so that its
size per entry matches a typical Adam update and both share one learning rate. No weight decay (the paper names none,
and the re-mixing matrix starts at the identity). A parameter of shape [..., rows, columns] is a stack of matrices,
each orthogonalised on its own (our correction holds one matrix a layer).
"""

import torch

NS_COEFFICIENTS = (3.4445, -4.7750, 2.0315)


@torch.no_grad()
def orthogonalise(g: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Approximately U V^T of each trailing matrix of ``g`` (its singular values pushed towards 1)."""
    a, b, c = NS_COEFFICIENTS
    x = g.to(torch.bfloat16)
    transposed = x.shape[-2] > x.shape[-1]
    if transposed:
        x = x.transpose(-2, -1)
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + eps)
    for _ in range(steps):
        s = x @ x.transpose(-2, -1)
        x = a * x + (b * s + c * s @ s) @ x
    if transposed:
        x = x.transpose(-2, -1)
    return x.to(g.dtype)


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr: float, momentum: float = 0.95, nesterov: bool = True, ns_steps: int = 5):
        super().__init__(params, dict(lr=lr, momentum=momentum, nesterov=nesterov, ns_steps=ns_steps))

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            mu = group["momentum"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.ndim < 2:
                    raise ValueError("Muon updates matrices only")
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(p)
                buf = state["momentum_buffer"]
                buf.mul_(mu).add_(p.grad)
                g = p.grad.add(buf, alpha=mu) if group["nesterov"] else buf
                update = orthogonalise(g, group["ns_steps"])
                update.mul_(0.2 * max(p.shape[-2], p.shape[-1]) ** 0.5)
                p.add_(update, alpha=-group["lr"])


class Combined:
    """Two optimisers behind the interface the training loop uses: ``param_groups`` (each keeps its ``base_lr``),
    ``step``, ``zero_grad`` and ``state``."""

    def __init__(self, *optimizers):
        self.optimizers = optimizers

    @property
    def param_groups(self):
        return [g for o in self.optimizers for g in o.param_groups]

    @property
    def state(self):
        out = {}
        for o in self.optimizers:
            out.update(o.state)
        return out

    def step(self):
        for o in self.optimizers:
            o.step()

    def zero_grad(self, set_to_none: bool = True):
        for o in self.optimizers:
            o.zero_grad(set_to_none=set_to_none)


def build(groups, betas, eps, matrix_ndim: int = 2) -> Combined:
    """Split each parameter group into its matrices (Muon) and its vectors (Adam), keeping lr and base_lr. A
    parameter with ``matrix_ndim`` or more dimensions is a matrix: 3 for a module that stacks one matrix a layer in
    a leading dimension (the neuron mask's correction, whose per-layer biases are then [layers, d] vectors)."""
    matrices, vectors = [], []
    for group in groups:
        rest = {k: v for k, v in group.items() if k != "params"}
        m = [p for p in group["params"] if p.requires_grad and p.ndim >= matrix_ndim]
        v = [p for p in group["params"] if p.requires_grad and p.ndim < matrix_ndim]
        if m:
            matrices.append({"params": m, **rest})
        if v:
            vectors.append({"params": v, **rest})
    optimizers = []
    if matrices:
        optimizers.append(Muon(matrices, lr=matrices[0]["lr"]))
    if vectors:
        optimizers.append(torch.optim.Adam(vectors, lr=vectors[0]["lr"], betas=betas, eps=eps))
    return Combined(*optimizers)
