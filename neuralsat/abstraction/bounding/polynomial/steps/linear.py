from beartype import beartype
import torch
from ....operators import Linear
from .. import paired
from ..registry import steps


@steps.register(Linear)
@beartype
class LinearStep:
    # Substitute affine layers into paired polynomial forms.
    def distance(self, operator, incoming, bounds):
        # Propagate a pairwise difference limit through this polynomial step.
        return torch.minimum(incoming @ operator.weight.abs().T, (bounds.upper-bounds.lower).unsqueeze(-1).flatten(1))

    def backward(self, form, operator, before, after, distance, output_distance, settings):
        # Substitute this operator into the retained paired polynomial form.
        return paired.affine(form, operator.weight, operator.bias, before, after, distance, output_distance)
