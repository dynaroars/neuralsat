from functools import singledispatch
from beartype import beartype
import torch
from ...constraints.affine.base import Constraint
from ...constraints.affine.nodes import NodeConstraint
from ...constraints.affine.splits import SplitConstraint
from ...constraints.affine.predicates import PredicateConstraint


@singledispatch
def rows(constraint, start, count, values):
    # Leave unregistered constraint representations outside affine clipping.
    return None


@rows.register(Constraint)
@beartype
def __affine(constraint: Constraint, start: int, count: int, values):
    # Slice ordinary affine inequalities without constructing an identity multiplier.
    return ({name: value[:, start:start+count] for name, value in constraint.coefficients.items()},
            -constraint.rhs[:, start:start+count])


@rows.register(PredicateConstraint)
@beartype
def __predicates(constraint: PredicateConstraint, start: int, count: int, values):
    # Remove inactive padding while retaining each conjunctive predicate inequality.
    terms, bias = __affine(constraint, start, count, values)
    active = constraint.active[:, start:start+count]
    return ({name: value*active.reshape(*active.shape, *((1,)*(value.ndim-2)))
             for name, value in terms.items()}, bias*active)


@rows.register(NodeConstraint)
@beartype
def __node(constraint: NodeConstraint, start: int, count: int, values):
    # Emit coordinate inequalities only when they hold across every objective scope.
    if constraint.scope is not None:
        return None
    prototype = values[constraint.node].lower
    coordinates = torch.arange(start, start+count, device=prototype.device)
    terms = prototype.new_zeros(prototype.shape[0], count, prototype[0].numel())
    terms[:, torch.arange(count, device=prototype.device), coordinates] = constraint.sign
    return {constraint.node: terms.reshape(prototype.shape[0], count, *prototype.shape[1:])}, -constraint.rhs[:, start:start+count]


@rows.register(SplitConstraint)
@beartype
def __splits(constraint: SplitConstraint, start: int, count: int, values):
    # Scatter selected history rows onto their signed split coordinates for each batch member.
    node = constraint.tensors['node'][:, start:start+count]
    sign = constraint.tensors['sign'][:, start:start+count]
    coordinate = constraint.tensors['coordinate'][:, start:start+count]
    terms = {}
    for identifier, name in zip(constraint.identifiers, constraint.nodes, strict=True):
        active = (node == identifier)*sign
        selected = torch.where(active != 0, coordinate, 0)
        prototype = values[name].lower
        value = prototype.new_zeros(prototype.shape[0], count, prototype[0].numel())
        value.scatter_(2, selected[:, :, None], active[:, :, None])
        terms[name] = value.reshape(prototype.shape[0], count, *prototype.shape[1:])
    return terms, -constraint.rhs[:, start:start+count]
