from beartype import beartype
import torch
from ..base import Operator
from .broadcast import align, unbroadcast
from ...bounding.intervals.bounds import Bounds


@beartype
class Sum(Operator):
    # Propagate an arbitrary number of broadcast summands.
    def interval(self, *inputs: Bounds) -> Bounds:
        # Enclose the broadcast sum over the supplied input intervals.
        return Bounds(sum(align(*(value.lower for value in inputs))), sum(align(*(value.upper for value in inputs))))

    def backward(self, wedge: torch.Tensor, inputs: tuple[Bounds, ...], slope: torch.Tensor | None) -> tuple[tuple[torch.Tensor | None, ...], torch.Tensor]:
        # Propagate objective coefficients through the broadcast sum and accumulate the affine intercept.
        return tuple(unbroadcast(wedge, value.lower.shape) for value in inputs), wedge.new_zeros(wedge.shape[:2])
