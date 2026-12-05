from beartype import beartype
import torch
from ...operators.relational.relu import PairedReLU
from ..intervals.bounds import Bounds
from ..propagation.diffpoly import relu_difference
from .forms import linear, product
from .registry import contribute
from .relu import constraints, linear_offset


@contribute.register(PairedReLU)
@beartype
def paired(operator, builder, node):
    # Combine both ReLU executions, DiffPoly planes, sector relations, and paired polynomial residuals.
    left, right, delta = (builder.forms[name] for name in node.parents)
    bounds = tuple(Bounds(builder.values[name].lower.to(left.weight), builder.values[name].upper.to(left.weight)) for name in node.parents)
    width = left.bias.shape[1]
    output = builder.forms[node.name]
    a, b = output.select(slice(0, width)), output.select(slice(width, 2*width))
    constraints(builder, left, a, bounds[0])
    constraints(builder, right, b, bounds[1])
    difference = a-b
    builder.bank.add('sector', product(difference, delta-difference))
    low, high = bounds[2].lower.unsqueeze(-1).flatten(1), bounds[2].upper.unsqueeze(-1).flatten(1)
    crossing = (low < 0) & (high > 0)
    span = torch.where(crossing, high-low, 1.)
    upper_slope = torch.where(crossing, high/span, (low >= 0).to(low))
    lower_slope = torch.where(crossing, -low/span, (high <= 0).to(low))
    upper_bias = torch.where(crossing, -low*upper_slope, 0.)
    lower_bias = torch.where(crossing, low*high/span, 0.)
    builder.bank.add('diffpoly', linear(delta.scale(upper_slope).shift(upper_bias)-difference))
    builder.bank.add('diffpoly', linear(difference-delta.scale(lower_slope).shift(lower_bias)))
    envelope = relu_difference(*bounds, curvature=builder.settings.diffpoly_curvature)
    q, k, error = (value.unsqueeze(-1).flatten(1) for value in (envelope.quadratic, envelope.linear, envelope.error_radius))
    residual = product(left+right, delta).scale(-q).add(difference-delta.scale(k))
    radius = linear_offset(difference, error)
    builder.bank.add('polynomial', residual.add(radius))
    builder.bank.add('polynomial', residual.scale(-1).add(radius))
