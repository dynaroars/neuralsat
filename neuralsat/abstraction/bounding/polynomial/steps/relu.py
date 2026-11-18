from beartype import beartype
import torch
from ....operators import ReLU
from .. import paired
from ..registry import steps


@steps.register(ReLU)
@beartype
class ReluStep:
    # Substitute a quadratic ReLU-difference relaxation into a paired polynomial form.
    def distance(self, operator, incoming, bounds):
        # Propagate a pairwise difference limit through this polynomial step.
        return torch.minimum(incoming, (bounds.upper-bounds.lower).unsqueeze(-1).flatten(1))

    def backward(self, form, operator, before, after, distance, output_distance, settings):
        # Substitute this operator into the retained paired polynomial form.
        return paired.relu(form, before, after, distance, output_distance, settings.diffpoly_curvature)
