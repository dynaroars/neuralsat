from beartype import beartype
import torch
from ...bounding.intervals.bounds import Bounds


@beartype
class ReciprocalCurve:
    # Enclose reciprocal values and affine planes away from zero.
    def interval(self, value: Bounds) -> Bounds:
        # Enclose the reciprocal over the supplied input intervals.
        if (value.lower <= 0).any():
            raise ValueError('CLAD reciprocal requires strictly positive inputs.')
        return Bounds(value.upper.reciprocal(), value.lower.reciprocal())

    def planes(self, lower: torch.Tensor, upper: torch.Tensor, position: torch.Tensor | int | float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # Construct lower and upper affine planes over the supplied input interval.
        if (lower <= 0).any():
            raise ValueError('CLAD reciprocal requires strictly positive inputs.')
        point = lower+position*(upper-lower)
        return -point.reciprocal().square(), 2/point, -1/(lower*upper), 1/lower+1/upper
