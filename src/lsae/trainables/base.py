"""What the training loop needs from anything it trains."""

from dataclasses import dataclass, field

import torch

from lsae.objectives.objective import Count


@dataclass
class Batch:
    """Raw activations for one step, positions flattened: [tokens, width]."""

    x_in: torch.Tensor
    x_tgt: torch.Tensor
    tokens: torch.Tensor | None = None  # [contexts, positions], for a trainable that also runs the model on them


@dataclass
class StepOutput:
    task_loss: torch.Tensor  # reconstruction (or, for a mask, divergence from the model)
    aux_loss: torch.Tensor  # already weighted; zero when unused
    counts: dict[str, Count]  # what the sparsity objective may constrain
    acts: torch.Tensor | None  # detached activations, [tokens, units]; None where they are not kept
    metrics: dict[str, float] = field(default_factory=dict)
    n_tokens: int = 0  # tokens this step was scored on
