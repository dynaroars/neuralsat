from ...representation.wedges.sparse import SparseWedge
from beartype import beartype
import torch
from .relu import ReLU
from ..base import Operator
from ...bounding.intervals.bounds import Bounds


@beartype
class PReLU(Operator):
    # Relax a ReLU with a learned negative-side slope.
    def __init__(self, slope: torch.Tensor | float):
        # Store the negative-side slope used by the parameterized ReLU relaxation.
        self.slope = slope.detach().clone() if isinstance(slope, torch.Tensor) else slope

    def initialize_slope(self, inputs: tuple[Bounds, ...], rows: int):
        # Reuse ReLU slopes for the exact decomposition a*x + (1-a)*ReLU(x).
        return ReLU().initialize_slope(inputs, rows)

    def refinement_inputs(self, parents: tuple[str, ...]) -> tuple[str, ...]:
        # Refine inputs before constructing parameterized activation envelopes.
        return parents

    def __weight(self, value):
        # Broadcast learned negative slopes to the input's channel layout.
        weight = torch.as_tensor(self.slope, device=value.device, dtype=value.dtype)
        if weight.numel() == 1:
            return weight.reshape((1,)*value.ndim)
        if value.ndim < 2:
            raise ValueError('A scalar input requires a scalar PReLU slope.')
        return weight.reshape(1, -1, *((1,)*(value.ndim-2)))

    def interval(self, value: Bounds) -> Bounds:
        # Enclose parameterized ReLU over the supplied input intervals.
        slope = self.__weight(value.lower)
        left = torch.where(value.lower >= 0, value.lower, value.lower*slope)
        right = torch.where(value.upper >= 0, value.upper, value.upper*slope)
        crossing = (value.lower <= 0) & (value.upper >= 0)
        low, high = torch.minimum(left, right), torch.maximum(left, right)
        return Bounds(torch.where(crossing, torch.minimum(low, torch.zeros_like(low)), low),
                      torch.where(crossing, torch.maximum(high, torch.zeros_like(high)), high))

    def backward(self, wedge: torch.Tensor, inputs: tuple[Bounds, ...], slope: torch.Tensor | None) -> tuple[tuple[torch.Tensor | None, ...], torch.Tensor]:
        # Propagate objective coefficients through parameterized ReLU and accumulate the affine intercept.
        negative_slope = self.__weight(inputs[0].lower)[:, None]
        parents, bias = ReLU().backward(wedge*(1-negative_slope), inputs, slope)
        return (parents[0]+wedge*negative_slope,), bias

    def sparse_backward(self, wedge: SparseWedge, inputs: tuple[Bounds, ...], slope: torch.Tensor | None) -> tuple[tuple[torch.Tensor | SparseWedge | None, ...], torch.Tensor]:
        # Propagate sparse output coefficients using the operator's supported sparse rule.
        return self.backward(wedge.dense(), inputs, slope)
