import torch
from beartype import beartype
from ..base import Operator
from ...bounding.intervals.bounds import Bounds


@beartype
class BranchMargin(Operator):
    # Combine decoder branch expressions into an interval and affine margin bound.
    def forward(self, value: torch.Tensor) -> torch.Tensor:
        # Combine concrete branch values into the geometric margin.
        if value.shape[-1] < 2:
            raise ValueError('A branch margin requires a floor branch and at least one other branch.')
        return torch.maximum(value[..., -1], value[..., :-1].amin(-1))

    def interval(self, value: Bounds) -> Bounds:
        # Enclose the decoder branch margin over the supplied input intervals.
        return Bounds(self.forward(value.lower), self.forward(value.upper))

    def refinement_inputs(self, parents: tuple[str, ...]) -> tuple[str, ...]:
        # Identify parent nodes whose intervals should be tightened before relaxing this operator.
        return parents

    def backward(self, wedge: torch.Tensor, inputs: tuple[Bounds, ...], slope: torch.Tensor | None):
        # Propagate objective coefficients through the decoder branch margin and accumulate the affine intercept.
        bounds = self.interval(inputs[0])
        bias = bounds.minimum(wedge)
        return (None,), bias
