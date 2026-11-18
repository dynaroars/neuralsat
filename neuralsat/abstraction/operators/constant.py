from beartype import beartype
import torch
from .base import Operator
from ..bounding.intervals.bounds import Bounds


@beartype
class Constant(Operator):
    # Introduce fixed graph values with no dependence on the anchor input.
    def __init__(self, value: torch.Tensor):
        # Retain the fixed tensor value introduced into the graph.
        self.value = value.detach().clone()

    def interval(self, *anchors: Bounds) -> Bounds:
        # Enclose the stored constant over the supplied input intervals.
        value = self.value.unsqueeze(0)
        if anchors:
            value = value.expand(anchors[0].lower.shape[0], *self.value.shape)
        return Bounds(value, value)

    def backward(self, wedge: torch.Tensor, inputs: tuple[Bounds, ...],
                 slope: torch.Tensor | None) -> tuple[tuple[None, ...], torch.Tensor]:
        # Propagate objective coefficients through the stored constant and accumulate the affine intercept.
        bias = (wedge*self.value).unsqueeze(-1).flatten(2).sum(-1)
        return (None,)*len(inputs), bias
