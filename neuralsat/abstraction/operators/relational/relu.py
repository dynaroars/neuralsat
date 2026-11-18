from ...bounding.propagation.signs import split
from beartype import beartype
import torch
from ..base import Operator
from ..activation import ReLU
from ...bounding.intervals.bounds import Bounds
from ....settings import DEFAULTS


@beartype
class PairedReLU(Operator):
    # Relax two ReLU executions together using bounds on their input difference.
    def __init__(self, fraction: float = DEFAULTS.diffpoly_fraction):
        # Set the initial fraction of opposing coefficients assigned to the shared difference.
        self.fraction = fraction

    def interval(self, left: Bounds, right: Bounds, difference: Bounds) -> Bounds:
        # Enclose the paired ReLU outputs over the supplied input intervals.
        return Bounds(torch.stack((left.lower.relu(), right.lower.relu()), 1),
                      torch.stack((left.upper.relu(), right.upper.relu()), 1))

    def refinement_inputs(self, parents: tuple[str, ...]) -> tuple[str, ...]:
        # Identify parent nodes whose intervals should be tightened before relaxing this operator.
        return parents

    def initialize_slope(self, inputs: tuple[Bounds, ...], rows: int):
        # Allocate the operator's relaxation parameters for every subproblem and objective row.
        left, right, difference = inputs
        lo, hi = difference.lower[:, None], difference.upper[:, None]
        # Initialize planes for min(0, delta) <= ReLU(x)-ReLU(y) <= max(0, delta).
        crossing = (lo < 0) & (hi > 0)
        span = torch.where(crossing, hi - lo, 1.)
        low = torch.where(lo >= 0, 0., torch.where(hi <= 0, 1., -lo/span))
        high = torch.where(lo >= 0, 1., torch.where(hi <= 0, 0., hi/span))
        a, b = ReLU().initialize_slope((left,), rows), ReLU().initialize_slope((right,), rows)
        fraction = torch.full_like(a, self.fraction)
        return torch.stack((a, b, fraction, low.expand_as(a), high.expand_as(a)), 2)

    def backward(self, wedge, inputs, slope):
        # Propagate objective coefficients through the paired ReLU outputs and accumulate the affine intercept.
        parameters = self.initialize_slope(inputs, wedge.shape[1]) if slope is None else slope.clamp(0, 1)
        left, right, difference = inputs
        a, b = wedge.unbind(2)
        ax, ay, fraction, low, high = parameters.unbind(2)
        lo, hi = difference.lower[:, None], difference.upper[:, None]
        # Shift each difference plane to enclose both interval endpoints.
        lower_bias = torch.minimum(lo.clamp(max=0)-low*lo, hi.clamp(max=0)-low*hi)
        upper_bias = torch.maximum(lo.clamp(min=0)-high*lo, hi.clamp(min=0)-high*hi)
        # Use exact difference slopes when both ReLUs are active or both are inactive.
        active = (left.lower[:, None] >= 0) & (right.lower[:, None] >= 0)
        dead = (left.upper[:, None] <= 0) & (right.upper[:, None] <= 0)
        low = torch.where(active | dead, active.to(low), low)
        high = torch.where(active | dead, active.to(high), high)
        lower_bias = torch.where(active | dead, 0., lower_bias)
        upper_bias = torch.where(active | dead, 0., upper_bias)
        # Extract opposing coefficients into a shared ReLU difference term.
        # With full sharing, 3*ReLU(x)-2*ReLU(y) becomes ReLU(x)+2*(ReLU(x)-ReLU(y)).
        shared = fraction * (torch.minimum(a.clamp(min=0), (-b).clamp(min=0))
                             - torch.minimum((-a).clamp(min=0), b.clamp(min=0)))
        # Relax leftover coefficients independently and propagate the shared term through delta.
        x, bx = ReLU().backward(a-shared, (left,), ax)
        y, by = ReLU().backward(b+shared, (right,), ay)
        positive, negative = split(shared)
        delta = positive*low + negative*high
        bias = positive*lower_bias + negative*upper_bias
        return (x[0], y[0], delta), bx + by + bias.unsqueeze(-1).flatten(2).sum(-1)
