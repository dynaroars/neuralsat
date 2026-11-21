from beartype import beartype
from dataclasses import dataclass
import torch
from ..intervals.bounds import Bounds
from ...constraints.affine.base import Condition
from ...representation.graph.structure import Graph
from ...representation.state.relaxation import BoundState
from ...representation.wedges.protocol import Wedge
from ...representation.wedges.dispatch import propagate, concretize
from ...constraints.domains.box import BoxDomain
from ...constraints.hidden.indicator import accumulate, propagate as propagate_indicator


@beartype
@dataclass
class BoundResult:
    # Retain the lower bound, input coefficients, intermediate coefficients, and intercept.
    lower: torch.Tensor
    input_wedges: dict[str, Wedge]
    wedges: dict[str, Wedge]
    intercept: torch.Tensor


@beartype
def backward(graph: Graph, bounds: dict[str, Bounds], objectives: dict[str, Wedge],
             state: BoundState, constraints: tuple[Condition, ...] = (), *, domain: BoxDomain | None = None) -> BoundResult:
    # Propagate affine objectives and constraint terms backward to their input-domain minimum.
    if not objectives:
        raise ValueError('At least one objective term is required.')
    batches = {value.lower.shape[0] for value in bounds.values()}
    if len(batches) != 1:
        raise ValueError('Every node must have the same batch size.')
    rows = {value.shape[1] for value in objectives.values()}
    if len(rows) != 1:
        raise ValueError('Objective terms must share their row count.')
    for name, value in objectives.items():
        if name not in bounds or value.shape[:1] + value.shape[2:] != bounds[name].lower.shape:
            raise ValueError('Objective dimensions must match their graph node.')
    # Accumulate affine objective coefficients from all downstream graph paths.
    pending = dict(objectives)
    indicators = {}
    prototype = next(iter(objectives.values()))
    intercept = prototype.new_zeros(prototype.shape[:2])
    # Add nonnegative multiples of feasible nonpositive constraints to obtain a lower bound.
    for constraint in constraints:
        terms, bias = constraint.terms(state.beta[constraint.name].clamp(min=0))
        for name, value in terms.items():
            accumulate(value, name, pending, indicators)
        intercept = intercept + bias
    wedges = {}
    for node in reversed(graph.nodes):
        if node.name not in pending:
            continue
        wedge = pending.pop(node.name)
        wedges[node.name] = wedge
        inputs = tuple(bounds[name] for name in node.parents)
        if node.name in indicators:
            parents, bias = propagate_indicator(node.operator, wedge, inputs, state.slope.get(node.name), indicators[node.name])
        else:
            parents, bias = propagate(wedge, node.operator, inputs, state.slope.get(node.name))
        intercept = intercept + bias
        for name, value in zip(node.parents, parents, strict=True):
            if value is None:
                continue
            pending[name] = pending.get(name, 0) + value
    if not set(pending) <= set(graph.inputs):
        raise ValueError('An objective or constraint references an unknown node.')
    support = BoxDomain() if domain is None else domain
    # Minimize the remaining input affine form over the chosen domain.
    lower = intercept + support.minimum(pending, bounds)
    return BoundResult(lower, pending, wedges, intercept)
