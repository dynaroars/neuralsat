from dataclasses import dataclass, replace
from functools import singledispatch
from copy import copy
from beartype import beartype
import torch
from ...constraints.affine.base import Condition, Constraint
from ...constraints.affine.nodes import NodeConstraint
from ...constraints.affine.splits import SplitConstraint
from ...constraints.affine.predicates import PredicateConstraint
from ...constraints.affine.phase_relation import PhaseRelation


@beartype
@dataclass(frozen=True)
class SelectedConstraint:
    # Select subproblem rows while retaining a condition's original objective scope and multiplier convention.
    original: Condition
    indices: torch.Tensor
    batch: int

    @property
    def name(self):
        # Preserve the original constraint's cache identity.
        return self.original.name

    @property
    def rhs(self):
        # Expose the selected right-hand sides and constraint-row count.
        return self.original.rhs[self.indices]

    @property
    def nodes(self):
        # Preserve the original graph dependency list for the condition protocol.
        return self.original.nodes

    def terms(self, multipliers):
        # Evaluate full objective scopes and gather only the chosen subproblems.
        expanded = multipliers.new_zeros(self.batch, *multipliers.shape[1:]).index_copy(0, self.indices, multipliers)
        terms, bias = self.original.terms(expanded.to(self.original.rhs))
        return {name: value[self.indices] for name, value in terms.items()}, bias[self.indices]


@singledispatch
def select(condition, indices, batch, dtype):
    # Retain full objective scopes for a condition without a registered direct batch adapter.
    return SelectedConstraint(condition, indices, batch)


@select.register(NodeConstraint)
def __node(condition, indices, batch, dtype):
    # Slice node guards directly while keeping their per-objective scope unchanged.
    prototype = condition.rhs.new_zeros(indices.numel(), *condition.shape).to(dtype)
    return NodeConstraint(condition.name, condition.node, prototype, sign=condition.sign, scope=condition.scope)


@select.register(Constraint)
def __affine(condition, indices, batch, dtype):
    # Promote selected affine coefficients together with their right-hand sides.
    return replace(condition, coefficients={name: value[indices].to(dtype) for name, value in condition.coefficients.items()},
                   rhs=condition.rhs[indices].to(dtype))


@select.register(PredicateConstraint)
def __predicates(condition, indices, batch, dtype):
    # Preserve active and self-predicate masking while selecting the affine coefficient batch.
    return replace(__affine(condition, indices, batch, dtype), active=condition.active[indices])


@select.register(SplitConstraint)
def __split(condition, indices, batch, dtype):
    # Slice split histories without remapping graph identifiers or neuron coordinates.
    result = copy(condition)
    result.tensors = {name: value[indices] for name, value in condition.tensors.items()}
    result.rhs = condition.rhs[indices].to(dtype)
    result.history_slots = condition.history_slots[indices]
    return result


@select.register(PhaseRelation)
def __phase(condition, indices, batch, dtype):
    # Select phase equalities without expanding the multiplier batch back to its parent size.
    result = copy(condition)
    for name in ('active', 'coordinate', 'slope', 'history_slots', 'rhs'):
        setattr(result, name, getattr(condition, name)[indices])
    result.slope, result.rhs = result.slope.to(dtype), result.rhs.to(dtype)
    return result
