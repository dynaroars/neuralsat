from beartype import beartype
import torch
from ..base import Operator
from .broadcast import unbroadcast
from ...bounding.intervals.bounds import Bounds


@beartype
class ElementwiseAffine(Operator):
    # Apply fixed elementwise scales and offsets to input bounds.
    def __init__(self, weight, bias):
        # Store the fixed elementwise weight and bias used by bound propagation.
        self.weight, self.bias = weight, bias

    def interval(self, value: Bounds) -> Bounds:
        # Enclose elementwise scaling and offsets over the supplied input intervals.
        left, right = value.lower*self.weight, value.upper*self.weight
        return Bounds(torch.minimum(left, right)+self.bias, torch.maximum(left, right)+self.bias)

    def backward(self, wedge: torch.Tensor, inputs: tuple[Bounds, ...], slope: torch.Tensor | None) -> tuple[tuple[torch.Tensor | None, ...], torch.Tensor]:
        # Propagate objective coefficients through elementwise scaling and offsets and accumulate the affine intercept.
        return (unbroadcast(wedge*self.weight, inputs[0].lower.shape),), (wedge*self.bias).unsqueeze(-1).flatten(2).sum(-1)
