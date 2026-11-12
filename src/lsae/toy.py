"""The toy model of T5: a hand-built two-layer residual MLP computing (a XOR b) AND (c XOR d).

After "Cross-Layer Transcoders are incentivized to learn Unfaithful Circuits" (LessWrong,
2 Feb 2026). Inputs a, b, c, d are +1 or -1. The residual stream has nine directions, one
per value: a, b, c, d, then e, f, g, h, then i.

    layer 0:  e = ReLU(a - b - 1)   f = ReLU(b - a - 1)   g = ReLU(c - d - 1)   h = ReLU(d - c - 1)
    layer 1:  i = ReLU(e + f + g + h - 1)

e + f is 1 exactly when a and b differ, g + h likewise for c and d, and i is 1 exactly when
both hold. The data is all sixteen inputs.
"""

import itertools

import torch

from lsae.trainables.base import Batch

A, B, C, D_, E, F, G, H, I = range(9)
WIDTH = 9
N_LAYERS = 2
INTERMEDIATES = slice(E, H + 1)


class ToyModel:
    n_layers = N_LAYERS
    width = WIDTH

    def inputs(self) -> torch.Tensor:
        return torch.tensor(list(itertools.product((1.0, -1.0), repeat=4)))

    def layer0(self, x: torch.Tensor) -> torch.Tensor:
        a, b, c, d = x.T
        return torch.stack([torch.relu(a - b - 1), torch.relu(b - a - 1),
                            torch.relu(c - d - 1), torch.relu(d - c - 1)], dim=1)

    def output(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.layer0(x).sum(1) - 1)

    def batch(self) -> Batch:
        """MLP inputs and outputs of both layers in the residual stream: [16, 2, 9] each."""
        x = self.inputs()
        stream0 = torch.zeros(x.shape[0], WIDTH)
        stream0[:, A:D_ + 1] = x
        out0 = torch.zeros_like(stream0)
        out0[:, INTERMEDIATES] = self.layer0(x)
        out1 = torch.zeros_like(stream0)
        out1[:, I] = self.output(x)
        return Batch(x_in=torch.stack([stream0, stream0 + out0], dim=1), x_tgt=torch.stack([out0, out1], dim=1))

    def labels(self) -> torch.Tensor:
        return self.output(self.inputs()) > 0.5

    def ablated_accuracy(self) -> float:
        """Accuracy with the second layer's neuron removed: the output is then always 0."""
        return float((~self.labels()).float().mean())


class ToySource:
    """The same batch of all sixteen inputs, ``steps`` times."""

    reader = "toy"

    def __init__(self, model: ToyModel, steps: int, device: str):
        self.batch = model.batch()
        self.batch = Batch(x_in=self.batch.x_in.to(device), x_tgt=self.batch.x_tgt.to(device))
        self.steps = steps

    def __len__(self) -> int:
        return self.steps

    def __iter__(self):
        for _ in range(self.steps):
            yield self.batch
