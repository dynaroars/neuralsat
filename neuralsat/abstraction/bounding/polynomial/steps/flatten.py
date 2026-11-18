from beartype import beartype
import torch
from ....operators import Flatten
from .. import paired
from ..registry import steps


@steps.register(Flatten)
@beartype
class FlattenStep:
    # Preserve polynomial coordinates through a flatten transformation.
    def distance(self, operator, incoming, bounds):
        # Propagate a pairwise difference limit through this polynomial step.
        return incoming

    def backward(self, form, operator, before, after, distance, output_distance, settings):
        # Substitute this operator into the retained paired polynomial form.
        return form
