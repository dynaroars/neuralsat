from beartype import beartype
import torch
from ...representation.wedges.dispatch import concretize


@beartype
class BoxDomain:
    # Concretize affine coefficients over independent input intervals.
    @property
    def signature(self):
        # Identify independent-box support for conservative case grouping.
        return (type(self),)

    def empty(self, bounds):
        # Report that validated finite box bounds are nonempty.
        return False

    def feasible(self, bounds):
        # Mark every validated independent box as nonempty in its verification batch.
        value = next(iter(bounds.values())).lower
        return torch.ones(value.shape[0], device=value.device, dtype=torch.bool)

    def minimum(self, wedges, bounds):
        # Sum independent affine minima over all referenced input boxes.
        return sum(concretize(value, bounds[name]) for name, value in wedges.items())
