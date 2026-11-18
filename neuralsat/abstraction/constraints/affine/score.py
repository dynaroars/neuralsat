from dataclasses import dataclass
from beartype import beartype
import torch
from .predicates import weights


@beartype
def identity(lower, state):
    # Optimize the supplied affine lower bound without changing its numerical objective.
    return lower


@beartype
@dataclass
class PredicateScore:
    # Normalize predicate multipliers into a lower bound on the maximum active residual.
    offset: torch.Tensor
    active: torch.Tensor
    name: str

    def denominator(self, state):
        # Count only active predicate weights and exclude domain or split multipliers.
        return 1+weights(state.beta[self.name], self.active).sum(-1)

    def __call__(self, lower, state):
        # Evaluate the convex-combination margin used for optimization and best-state retention.
        return (lower+self.offset)/self.denominator(state)
