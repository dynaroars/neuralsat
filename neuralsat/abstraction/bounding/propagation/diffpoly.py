from beartype import beartype
from dataclasses import dataclass
import torch
from ..intervals.bounds import Bounds


@beartype
def quadratic_range(quadratic, linear, lower, upper):
    # Compute quadratic extrema from endpoints and any interior stationary point.
    left = quadratic * lower.square() + linear * lower
    right = quadratic * upper.square() + linear * upper
    safe = torch.where(quadratic != 0, quadratic, torch.ones_like(quadratic))
    stationary = -linear / (2 * safe)
    inside = (quadratic != 0) & (stationary >= lower) & (stationary <= upper)
    value = quadratic * stationary.square() + linear * stationary
    lo, hi = torch.minimum(left, right), torch.maximum(left, right)
    return torch.where(inside, torch.minimum(lo, value), lo), torch.where(inside, torch.maximum(hi, value), hi)


@beartype
@dataclass(frozen=True)
class DifferenceRelaxation:
    # Represent a quadratic paired-ReLU approximation with an explicit residual enclosure.
    quadratic: torch.Tensor
    linear: torch.Tensor
    error_radius: torch.Tensor

    def concretize(self, left: Bounds, right: Bounds, difference: Bounds) -> Bounds:
        # Combine the quadratic contribution and residual enclosure into a paired-difference bound.
        factor_lower = self.quadratic * (left.lower + right.lower) + self.linear
        factor_upper = self.quadratic * (left.upper + right.upper) + self.linear
        products = torch.stack((factor_lower * difference.lower, factor_lower * difference.upper,
                                factor_upper * difference.lower, factor_upper * difference.upper))
        lower = products.amin(0) - self.error_radius
        upper = products.amax(0) + self.error_radius
        return Bounds(torch.maximum(lower, left.lower.relu() - right.upper.relu()),
                      torch.minimum(upper, left.upper.relu() - right.lower.relu()))


@beartype
def relu_difference(left: Bounds, right: Bounds, difference: Bounds, *, curvature: float) -> DifferenceRelaxation:
    # Construct a quadratic enclosure of the difference between two ReLU values.
    if not 0 <= curvature <= 1:
        raise ValueError('Curvature fraction must lie in [0, 1].')
    if left.lower.shape != right.lower.shape or difference.lower.shape != left.lower.shape:
        raise ValueError('Paired bounds must have equal batched shapes.')
    lower, upper = torch.minimum(left.lower, right.lower), torch.maximum(left.upper, right.upper)
    unstable = (lower < 0) & (upper > 0)
    span = torch.where(unstable, upper - lower, torch.ones_like(lower))
    q = torch.where(unstable, curvature * torch.minimum(upper, -lower) / span.square(), 0.)
    chord = torch.where(unstable, upper / span, (lower >= 0).to(lower.dtype))
    k = chord - q * (lower + upper)
    zero = torch.zeros_like(lower)
    negative_lower, negative_upper = quadratic_range(-q, -k, torch.minimum(lower, zero), torch.minimum(upper, zero))
    positive_lower, positive_upper = quadratic_range(-q, 1 - k, torch.maximum(lower, zero), torch.maximum(upper, zero))
    residual_lower = torch.minimum(negative_lower, positive_lower)
    residual_upper = torch.maximum(negative_upper, positive_upper)
    lipschitz = torch.stack(((-2 * q * lower - k).abs(), k.abs(),
                             (1 - k).abs(), (1 - k - 2 * q * upper).abs())).amax(0)
    reach = torch.maximum(difference.lower.abs(), difference.upper.abs())
    radius = torch.minimum(residual_upper - residual_lower, lipschitz * reach)
    radius = torch.where(unstable, radius, zero)
    return DifferenceRelaxation(q, k, radius)
