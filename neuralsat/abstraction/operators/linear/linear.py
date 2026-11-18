from beartype import beartype
import torch
from ..base import Operator
from ...bounding.intervals.bounds import Bounds


@beartype
class Linear(Operator):
    # Propagate fixed linear weights and their bias through interval and affine bounds.
    def __init__(self, weight: torch.Tensor, bias: torch.Tensor | None = None) -> None:
        # Store the fixed weight matrix and optional bias used by affine propagation.
        self.weight = weight.detach().clone()
        self.bias = torch.zeros_like(weight[:, 0]) if bias is None else bias.detach().clone()

    def interval(self, value: Bounds) -> Bounds:
        # Enclose the linear layer over the supplied input intervals.
        positive, negative = self.weight.clamp(min=0), self.weight.clamp(max=0)
        return Bounds(value.lower @ positive.T + value.upper @ negative.T + self.bias,
                      value.upper @ positive.T + value.lower @ negative.T + self.bias)

    def backward(self, wedge: torch.Tensor, inputs: tuple[Bounds, ...], slope: torch.Tensor | None) -> tuple[tuple[torch.Tensor | None, ...], torch.Tensor]:
        # Propagate objective coefficients through the linear layer and accumulate the affine intercept.
        return (wedge @ self.weight,), (wedge * self.bias).unsqueeze(-1).flatten(2).sum(-1)
