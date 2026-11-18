from beartype import beartype
import torch
from ..base import Operator
from ...bounding.intervals.bounds import Bounds
from ...representation.wedges.sparse import SparseWedge


@beartype
class Add(Operator):
    # Propagate a broadcast sum of two graph inputs.
    def interval(self, left: Bounds, right: Bounds) -> Bounds:
        # Enclose broadcast addition over the supplied input intervals.
        if left.lower.shape != right.lower.shape:
            raise ValueError('Abstract Add currently requires matching shapes.')
        return Bounds(left.lower + right.lower, left.upper + right.upper)

    def backward(self, wedge: torch.Tensor, inputs: tuple[Bounds, ...], slope: torch.Tensor | None) -> tuple[tuple[torch.Tensor | None, ...], torch.Tensor]:
        # Propagate objective coefficients through broadcast addition and accumulate the affine intercept.
        return (wedge, wedge), wedge.new_zeros(wedge.shape[:2])

    def sparse_backward(self, wedge: SparseWedge, inputs: tuple[Bounds, ...], slope: torch.Tensor | None) -> tuple[tuple[torch.Tensor | SparseWedge | None, ...], torch.Tensor]:
        # Propagate sparse output coefficients using the operator's supported sparse rule.
        return (wedge, wedge), wedge.new_zeros(wedge.shape[:2])
