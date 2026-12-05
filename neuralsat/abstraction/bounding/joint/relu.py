from beartype import beartype
from functools import singledispatch
import torch
from ...operators import ReLU
from ...operators.batch import BatchLift
from ..propagation.relu_polynomial import envelope
from .forms import linear, product
from .registry import contribute


@beartype
def constraints(builder, before, activation, bounds):
    # Add ReLU hull inequalities, complementarity equalities, and quadratic residual bands to one bank.
    lower, upper = bounds.lower.unsqueeze(-1).flatten(1).to(before.weight), bounds.upper.unsqueeze(-1).flatten(1).to(before.weight)
    crossing = (lower < 0) & (upper > 0)
    span = torch.where(crossing, upper-lower, 1.)
    chord = torch.where(crossing, upper/span, (lower >= 0).to(lower))
    intercept = torch.where(crossing, -lower*chord, 0.)
    builder.bank.add('affine', linear(activation))
    builder.bank.add('affine', linear(activation-before))
    builder.bank.add('affine', linear(before.scale(chord).shift(intercept)-activation))
    builder.bank.add('quadratic', product(activation, activation-before), equality=True)
    q, k, elo, ehi = envelope(lower, upper, builder.settings.diffpoly_curvature)
    residual = product(before, before).scale(-q).add(activation-before.scale(k))
    builder.bank.add('polynomial', residual.add(linear_offset(activation, -elo)))
    builder.bank.add('polynomial', residual.scale(-1).add(linear_offset(activation, ehi)))


@beartype
def linear_offset(prototype, value):
    # Create a constant polynomial residual with the same lifted coordinate layout.
    return prototype.scale(0).shift(value)


@contribute.register(ReLU)
def __relu(operator, builder, node):
    # Register a single ReLU execution without relying on any application label.
    constraints(builder, builder.forms[node.parents[0]], builder.forms[node.name], builder.values[node.parents[0]])


@contribute.register(BatchLift)
def __batch(operator, builder, node):
    # Reuse ReLU relations across model samples and the generic wrapper envelopes for other lifted operators.
    from .envelopes import contribute as envelopes
    handler = lifted.dispatch(type(operator.operator))
    handler(operator, builder, node, envelopes)


@singledispatch
def lifted(operator, builder, node, fallback):
    # Preserve wrapped operator batch semantics for general backward envelopes.
    fallback(operator, builder, node)


@lifted.register(ReLU)
def __lifted_relu(operator, builder, node, fallback):
    # Apply scalar ReLU constraints directly to all flattened model-sample coordinates.
    __relu(operator, builder, node)
