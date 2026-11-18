from ...bounding.propagation.affine import mix
from ...representation.wedges.sparse import SparseWedge
from beartype import beartype
import torch
from ..base import Operator
from ...bounding.intervals.bounds import Bounds
from ....settings import DEFAULTS


@beartype
class Unary(Operator):
    # Apply a scalar curve's interval and affine-plane rules to tensor inputs.
    def __init__(self, curve):
        # Bind a scalar curve that supplies interval and affine-plane calculations.
        self.curve = curve

    def interval(self, value: Bounds) -> Bounds:
        # Enclose the configured scalar curve over the supplied input intervals.
        return self.curve.interval(value)

    def initialize_slope(self, inputs: tuple[Bounds, ...], rows: int) -> torch.Tensor | None:
        # Allocate the operator's relaxation parameters for every subproblem and objective row.
        return inputs[0].lower[:, None].expand(-1, rows, *inputs[0].lower.shape[1:]).new_full((inputs[0].lower.shape[0], rows, *inputs[0].lower.shape[1:]), DEFAULTS.slope_initial)

    def refinement_inputs(self, parents: tuple[str, ...]) -> tuple[str, ...]:
        # Identify parent nodes whose intervals should be tightened before relaxing this operator.
        return parents

    def backward(self, wedge: torch.Tensor, inputs: tuple[Bounds, ...], slope: torch.Tensor | None) -> tuple[tuple[torch.Tensor | None, ...], torch.Tensor]:
        # Propagate objective coefficients through the configured scalar curve and accumulate the affine intercept.
        lower, upper = inputs[0].lower[:, None], inputs[0].upper[:, None]
        position = torch.full_like(lower, DEFAULTS.slope_initial) if slope is None else slope.clamp(0, 1)
        low_slope, low_bias, high_slope, high_bias = self.curve.planes(lower, upper, position)
        output, intercept = mix(wedge, low_slope, high_slope, low_bias, high_bias, axes=tuple(range(2, wedge.ndim)))
        return (output,), intercept

    def sparse_backward(self, wedge: SparseWedge, inputs: tuple[Bounds, ...], slope: torch.Tensor | None) -> tuple[tuple[torch.Tensor | SparseWedge | None, ...], torch.Tensor]:
        # Propagate sparse output coefficients using the operator's supported sparse rule.
        result, bias = wedge.unary(self.curve, inputs[0], slope)
        return (result,), bias
