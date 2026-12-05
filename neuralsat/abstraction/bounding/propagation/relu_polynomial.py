from beartype import beartype
import torch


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
def envelope(lower: torch.Tensor, upper: torch.Tensor, curvature: float):
    # Bound the residual of a shared quadratic ReLU approximation over both activation phases.
    crossing = (lower < 0) & (upper > 0)
    span = torch.where(crossing, upper-lower, 1.)
    quadratic = torch.where(crossing, curvature*torch.minimum(upper, -lower)/span.square(), 0.)
    chord = torch.where(crossing, upper/span, (lower >= 0).to(lower))
    linear = chord-quadratic*(lower+upper)
    zero = torch.zeros_like(lower)
    nlo, nhi = quadratic_range(-quadratic, -linear, torch.minimum(lower, zero), torch.minimum(upper, zero))
    plo, phi = quadratic_range(-quadratic, 1-linear, torch.maximum(lower, zero), torch.maximum(upper, zero))
    return quadratic, linear, torch.minimum(nlo, plo), torch.maximum(nhi, phi)
