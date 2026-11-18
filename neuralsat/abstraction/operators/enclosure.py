from beartype import beartype
import torch
from .base import Operator
from ..bounding.intervals.bounds import Bounds
from ..bounding.intervals.support import terms as support_terms


@beartype
class EnclosedConstant(Operator):
    # Retain both floating-point endpoints enclosing an exact specification constant.
    def __init__(self, lower: torch.Tensor, upper: torch.Tensor):
        # Store immutable endpoint tensors independently of the graph's anchor input.
        self.lower, self.upper = lower.detach().clone(), upper.detach().clone()

    def interval(self, *anchors: Bounds) -> Bounds:
        # Broadcast the exact constant's enclosure over the verification batch.
        batch = anchors[0].lower.shape[0]
        return Bounds(self.lower.expand(batch, *self.lower.shape), self.upper.expand(batch, *self.upper.shape))

    def backward(self, wedge: torch.Tensor, inputs: tuple[Bounds, ...], slope):
        # Select the conservative constant endpoint for each affine coefficient sign.
        terms = support_terms(wedge, self.lower, self.upper)
        return (None,)*len(inputs), terms.unsqueeze(-1).flatten(2).sum(-1)
