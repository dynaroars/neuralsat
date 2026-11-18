from ...bounding.propagation.signs import split
from beartype import beartype
import torch
from ..base import Operator
from ...bounding.intervals.bounds import Bounds
from ...bounding.problems.simplex import normalize, project


@beartype
class Minimum(Operator):
    # Upper-bound the minimum using optimized weights on the probability simplex.
    def interval(self, value: Bounds) -> Bounds:
        # Enclose the minimum reduction over the supplied input intervals.
        if value.lower.ndim < 2 or value.lower.shape[-1] == 0:
            raise ValueError('Minimum requires a nonempty final feature axis.')
        return Bounds(value.lower.amin(-1), value.upper.amin(-1))

    def initialize_slope(self, inputs: tuple[Bounds, ...], rows: int) -> torch.Tensor:
        # Allocate the operator's relaxation parameters for every subproblem and objective row.
        value = inputs[0].lower
        return value.new_full((value.shape[0], rows, *value.shape[1:]), 1 / value.shape[-1])

    def project_slope(self, slope: torch.Tensor) -> None:
        # Project trainable relaxation parameters back into this operator's admissible domain.
        project(slope)

    def backward(self, wedge: torch.Tensor, inputs: tuple[Bounds, ...], slope: torch.Tensor | None):
        # Propagate objective coefficients through the minimum reduction and accumulate the affine intercept.
        value = inputs[0]
        weights = self.initialize_slope(inputs, wedge.shape[1]) if slope is None else slope.to(wedge)
        weights = normalize(weights)
        positive, negative = split(wedge)
        parent = negative.unsqueeze(-1) * weights
        intercept = positive * value.lower.amin(-1)[:, None]
        return (parent,), intercept.unsqueeze(-1).flatten(2).sum(-1)
