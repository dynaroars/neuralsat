from ...bounding.propagation.signs import split
from .broadcast import align, unbroadcast
from beartype import beartype
import torch
from ..base import Operator
from ...bounding.intervals.bounds import Bounds
from ....settings import DEFAULTS


@beartype
class Multiply(Operator):
    # Relax products with varying operands using bilinear envelope planes.
    def interval(self, left: Bounds, right: Bounds) -> Bounds:
        # Enclose elementwise products over the supplied input intervals.
        xl, yl = align(left.lower, right.lower)
        xu, yu = align(left.upper, right.upper)
        corners = torch.stack(torch.broadcast_tensors(xl*yl, xl*yu, xu*yl, xu*yu))
        return Bounds(corners.amin(0), corners.amax(0))

    def initialize_slope(self, inputs: tuple[Bounds, ...], rows: int) -> torch.Tensor | None:
        # Allocate the operator's relaxation parameters for every subproblem and objective row.
        shape = self.interval(*inputs).lower.shape
        return inputs[0].lower.new_full((shape[0], rows, *shape[1:]), DEFAULTS.slope_initial)

    def backward(self, wedge: torch.Tensor, inputs: tuple[Bounds, ...], slope: torch.Tensor | None) -> tuple[tuple[torch.Tensor | None, ...], torch.Tensor]:
        # Propagate objective coefficients through elementwise products and accumulate the affine intercept.
        x, y = inputs
        xl, yl = (value[:, None] for value in align(x.lower, y.lower))
        xu, yu = (value[:, None] for value in align(x.upper, y.upper))
        mixture = DEFAULTS.slope_initial if slope is None else slope.clamp(0, 1)
        lx, ly = mixture*yl+(1-mixture)*yu, mixture*xl+(1-mixture)*xu
        lb = -mixture*xl*yl-(1-mixture)*xu*yu
        ux, uy = mixture*yl+(1-mixture)*yu, mixture*xu+(1-mixture)*xl
        ub = -mixture*xu*yl-(1-mixture)*xl*yu
        positive, negative = split(wedge)
        left = unbroadcast(positive*lx+negative*ux, x.lower.shape)
        right = unbroadcast(positive*ly+negative*uy, y.lower.shape)
        return (left, right), (positive*lb+negative*ub).unsqueeze(-1).flatten(2).sum(-1)
