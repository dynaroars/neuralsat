from beartype import beartype
import torch
from ..propagation.diffpoly import quadratic_range
from .substitution import substitute


@beartype
def coordinates(bounds):
    # Convert interval endpoints into flattened midpoint and radius coordinates.
    midpoint = (bounds.lower.unsqueeze(-1).flatten(1) + bounds.upper.unsqueeze(-1).flatten(1)) / 2
    radius = (bounds.upper.unsqueeze(-1).flatten(1) - bounds.lower.unsqueeze(-1).flatten(1)) / 2
    return midpoint, radius


@beartype
def relu(form, before, after, distance, output_distance, curvature):
    # Substitute quadratic midpoint and difference envelopes for paired ReLU outputs.
    coefficients, first, second, error = relu_envelope(before, after, distance, output_distance,
                                                       curvature, form.linear.shape[1])
    return substitute(form, coefficients, first, second, error, 2*distance.shape[-1])


@beartype
def relu_envelope(before, after, distance, output_distance, curvature, rows):
    # Construct paired polynomial substitutions and residual errors for a ReLU frontier.
    lower, upper = before.lower.unsqueeze(-1).flatten(1), before.upper.unsqueeze(-1).flatten(1)
    middle, radius = coordinates(before)
    out_middle, out_radius = coordinates(after)
    out_radius = torch.where(out_radius > 0, out_radius, 1.)
    scale = torch.where(output_distance > 0, output_distance, 1.)
    unstable = (lower < 0) & (upper > 0)
    span = torch.where(unstable, upper-lower, 1.)
    q = torch.where(unstable, curvature * torch.minimum(upper, -lower) / span.square(), 0.)
    chord = torch.where(unstable, upper / span, (lower >= 0).to(lower.dtype))
    k = chord - q * (lower + upper)
    zero = torch.zeros_like(lower)
    nlo, nhi = quadratic_range(-q, -k, torch.minimum(lower, zero), torch.minimum(upper, zero))
    plo, phi = quadratic_range(-q, 1-k, torch.maximum(lower, zero), torch.maximum(upper, zero))
    elo, ehi = torch.minimum(nlo, plo), torch.maximum(nhi, phi)
    center, error = (elo+ehi)/2, (ehi-elo)/2
    mean = torch.stack(((q*middle.square()+k*middle+center-out_middle)/out_radius,
                        (2*q*middle+k)*radius/out_radius, q*radius.square()/out_radius,
                        q*distance.square()/(4*out_radius)), -1)
    difference = torch.stack((zero, (2*q*middle+k)*distance/scale,
                              2*q*radius*distance/scale, zero), -1)
    coefficients = torch.cat((mean, difference), 1)[:, None].expand(-1, rows, -1, -1)
    lip = torch.stack(((-2*q*lower-k).abs(), k.abs(), (1-k).abs(), (1-k-2*q*upper).abs())).amax(0)
    error = torch.cat((error/out_radius, torch.minimum(2*error, lip*distance)/scale), -1)
    width = lower.shape[1]
    idx = torch.arange(width, device=lower.device)
    missing = torch.full_like(idx, -1)
    first = torch.cat((torch.stack((missing, idx, idx, idx+width), -1),
                       torch.stack((missing, idx+width, idx, missing), -1)))
    second = torch.cat((torch.stack((missing, missing, idx, idx+width), -1),
                        torch.stack((missing, missing, idx+width, missing), -1)))
    return coefficients, first, second, error[:, None]


@beartype
def affine(form, weight, bias, before, after, distance, output_distance):
    # Substitute an affine layer into normalized midpoint and pair-difference coordinates.
    middle, radius = coordinates(before)
    out_middle, out_radius = coordinates(after)
    out_radius = torch.where(out_radius > 0, out_radius, 1.)
    scale = torch.where(output_distance > 0, output_distance, 1.)
    mean_map = weight[None] * radius[:, None] / out_radius[:, :, None]
    difference_map = weight[None] * distance[:, None] / scale[:, :, None]
    zero = torch.zeros_like(mean_map)
    transform = torch.cat((torch.cat((mean_map, zero), -1), torch.cat((zero, difference_map), -1)), 1)
    shift = (middle @ weight.T + bias - out_middle) / out_radius
    return form.affine(transform, torch.cat((shift, torch.zeros_like(shift)), -1))
