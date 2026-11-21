from dataclasses import dataclass
from functools import singledispatch
from beartype import beartype
import torch
from ...operators.activation.relu import ReLU
from ...operators.activation.prelu import PReLU
from ...operators.batch import BatchLift
from ...bounding.intervals.bounds import Bounds
from ...representation.wedges.batch import merge, restore
from ...representation.wedges.state import dense
from ...representation.slopes.view import materialize
from .hull import plane


@beartype
@dataclass(frozen=True)
class IndicatorTerm:
    # Carry coefficients of the phase indicator independently of activation values.
    coefficient: torch.Tensor


@singledispatch
def accumulate(value, name, pending, indicators):
    # Accumulate ordinary affine terms at their named graph nodes.
    pending[name] = pending.get(name, 0) + value


@accumulate.register(IndicatorTerm)
def __accumulate_indicator(value, name, pending, indicators):
    # Preserve phase coefficients until the matching activation relaxation is visited.
    indicators[name] = indicators.get(name, 0) + value.coefficient
    pending.setdefault(name, torch.zeros_like(value.coefficient))


@singledispatch
def propagate(operator, wedge, inputs, slope, coefficient):
    # Reject phase constraints unless the operator defines their joint relaxation.
    raise NotImplementedError(f'Indicator relaxation is not registered for {type(operator).__name__}.')


@propagate.register(BatchLift)
def __lifted(operator, wedge, inputs, slope, coefficient):
    # Propagate joint phase inequalities independently through model samples and sum their intercepts.
    batch, size = inputs[0].lower.shape[:2]
    values = tuple(Bounds.from_validated(value.lower.flatten(0, 1), value.upper.flatten(0, 1)) for value in inputs)
    parents, bias = propagate(operator.operator, merge(wedge), values,
                             None if slope is None else merge(slope), merge(coefficient))
    return tuple(restore(value, batch, size) for value in parents), bias.reshape(batch, size, -1).sum(1)


@propagate.register(ReLU)
def __relu(operator, wedge, inputs, slope, coefficient):
    # Bound a ReLU value and its phase indicator jointly with a shared affine plane.
    wedge = dense(wedge)
    lower, upper = inputs[0].lower[:, None], inputs[0].upper[:, None]
    slope = materialize(slope)
    slope = operator.initialize_slope(inputs, wedge.shape[1]) if slope is None else slope.clamp(0, 1)
    crossing = (lower < 0) & (upper > 0)
    gradient, bias = plane(wedge, coefficient, lower, upper, slope)
    gradient = torch.where(crossing, gradient, 0.)
    bias = torch.where(crossing, bias, torch.minimum(torch.zeros_like(coefficient), coefficient))
    gradient = torch.where(lower >= 0, wedge, gradient)
    bias = torch.where(lower >= 0, coefficient, torch.where(upper < 0, 0., bias))
    # Keep the zero-multiplier path bit-identical while retaining the cut derivative at zero.
    ordinary, ordinary_bias = operator.backward(wedge, inputs, slope)
    uncut = coefficient == 0
    gradient = gradient + torch.where(uncut, ordinary[0]-gradient, 0.).detach()
    intercept = bias.unsqueeze(-1).flatten(2).sum(-1)
    entire_uncut = uncut.unsqueeze(-1).flatten(2).all(-1)
    intercept = intercept + torch.where(entire_uncut, ordinary_bias-intercept, 0.).detach()
    return (gradient,), intercept


@propagate.register(PReLU)
def __prelu(operator, wedge, inputs, slope, coefficient):
    # Decompose PReLU into its linear part and the shared joint ReLU relaxation.
    wedge = dense(wedge)
    weight = torch.as_tensor(operator.slope, device=wedge.device, dtype=wedge.dtype)
    shape = (1,)*inputs[0].lower.ndim if weight.numel() == 1 else (1, -1, *((1,)*(inputs[0].lower.ndim-2)))
    weight = weight.reshape(shape)[:, None]
    parents, bias = __relu(ReLU(), wedge*(1-weight), inputs, slope, coefficient)
    return (parents[0]+wedge*weight,), bias
