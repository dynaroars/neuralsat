from beartype import beartype
import torch
from ..base import Operator
from ...bounding.intervals.bounds import Bounds


@beartype
class MatrixAffine(Operator):
    # Propagate a two-dimensional model matrix map with an explicit input-axis permutation.
    def __init__(self, weight: torch.Tensor, bias: torch.Tensor, axes: tuple[int, int]):
        # Retain the right-hand matrix, broadcast bias, and input permutation.
        if sorted(axes) != [0, 1] or weight.ndim != 2:
            raise ValueError('Matrix affine maps require a matrix and two-axis permutation.')
        self.weight, self.bias, self.axes = weight, bias, axes

    def interval(self, value: Bounds) -> Bounds:
        # Bound the permuted matrix product with its absolute weight matrix.
        order = (0, *(axis+1 for axis in self.axes))
        lower, upper = value.lower.permute(order), value.upper.permute(order)
        middle = ((lower+upper)/2)@self.weight+self.bias
        radius = ((upper-lower)/2)@self.weight.abs()
        return Bounds(middle-radius, middle+radius)

    def backward(self, wedge: torch.Tensor, inputs: tuple[Bounds, ...], slope: torch.Tensor | None):
        # Multiply objective rows by the transposed matrix and undo the input permutation.
        coefficient = (wedge@self.weight.T).permute(0, 1, *(axis+2 for axis in self.axes))
        bias = (wedge*self.bias).flatten(2).sum(-1)
        return (coefficient,), bias
