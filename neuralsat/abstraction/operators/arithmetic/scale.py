from beartype import beartype
import torch
from ..base import Operator
from ...bounding.intervals.bounds import Bounds
from ...representation.wedges.sparse import SparseWedge


@beartype
class Scale(Operator):
    # Propagate multiplication by a fixed scalar.
    def __init__(self, factor: int | float) -> None:
        # Store the scalar factor used to transform intervals and coefficients.
        self.factor = factor

    def interval(self, value: Bounds) -> Bounds:
        # Enclose fixed scalar multiplication over the supplied input intervals.
        left, right = value.lower * self.factor, value.upper * self.factor
        return Bounds(torch.minimum(left, right), torch.maximum(left, right))

    def backward(self, wedge: torch.Tensor, inputs: tuple[Bounds, ...], slope: torch.Tensor | None) -> tuple[tuple[torch.Tensor | None, ...], torch.Tensor]:
        # Propagate objective coefficients through fixed scalar multiplication and accumulate the affine intercept.
        return (wedge * self.factor,), wedge.new_zeros(wedge.shape[:2])

    def sparse_backward(self, wedge: SparseWedge, inputs: tuple[Bounds, ...], slope: torch.Tensor | None) -> tuple[tuple[torch.Tensor | SparseWedge | None, ...], torch.Tensor]:
        # Propagate sparse output coefficients using the operator's supported sparse rule.
        return (SparseWedge(wedge.tensor*self.factor, wedge.feature_shape),), wedge.new_zeros(wedge.shape[:2])
