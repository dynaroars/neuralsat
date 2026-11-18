from beartype import beartype
import torch
from ..base import Operator
from ...bounding.intervals.bounds import Bounds
from ...representation.wedges.sparse import SparseWedge


@beartype
class Flatten(Operator):
    # Flatten feature coordinates while preserving the verification batch axis.
    def interval(self, value: Bounds) -> Bounds:
        # Enclose feature flattening over the supplied input intervals.
        return Bounds(value.lower.unsqueeze(-1).flatten(1), value.upper.unsqueeze(-1).flatten(1))

    def backward(self, wedge: torch.Tensor, inputs: tuple[Bounds, ...], slope: torch.Tensor | None) -> tuple[tuple[torch.Tensor | None, ...], torch.Tensor]:
        # Propagate objective coefficients through feature flattening and accumulate the affine intercept.
        return (wedge.reshape(*wedge.shape[:2], *inputs[0].lower.shape[1:]),), wedge.new_zeros(wedge.shape[:2])

    def sparse_backward(self, wedge: SparseWedge, inputs: tuple[Bounds, ...], slope: torch.Tensor | None) -> tuple[tuple[torch.Tensor | SparseWedge | None, ...], torch.Tensor]:
        # Propagate sparse output coefficients using the operator's supported sparse rule.
        return (SparseWedge(wedge.tensor, tuple(inputs[0].lower.shape[1:])),), wedge.new_zeros(wedge.shape[:2])
