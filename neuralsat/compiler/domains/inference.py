from beartype import beartype
import torch
from ...language.tensor.data import constant_elements
from ...language.numerics.precision import enclose
from ...abstraction.bounding.intervals.bounds import Bounds
from ...abstraction.constraints.domains import CoupledDomain, Coupling
from ...common.registry import Registry

domain_rules = Registry('Input-domain inference')
coupling_rules = Registry('Input-relation inference')


@beartype
def leaves(expressions):
    # Flatten conjunctions and universal tensor reductions into asserted leaves.
    pending = list(expressions)
    while pending:
        expression = pending.pop()
        if expression.operator in ('and', 'all'):
            pending.extend(reversed(expression.operands))
            continue
        yield expression


@beartype
def constants(expression, settings, side):
    # Enclose exact specification constants on the requested computational side.
    values = [getattr(enclose(value.value, dtype=settings.dtype), side) for value in constant_elements(expression)]
    return torch.tensor(values, device=settings.device, dtype=getattr(torch, settings.dtype)).reshape(expression.shape)


@beartype
def infer(specification, settings, memo=None):
    # Intersect explicit scalar or tensor limits into a finite box for each symbol.
    intervals = {name: [torch.full(symbol.shape, -torch.inf, device=settings.device, dtype=getattr(torch, settings.dtype)),
                        torch.full(symbol.shape, torch.inf, device=settings.device, dtype=getattr(torch, settings.dtype))]
                 for name, symbol in specification.symbols.items()}
    from .views import predicate
    from .checks import combine, intersect
    checks = []
    for expression in leaves(specification.assertions):
        check = predicate(expression, memo)
        if check is not None:
            checks.append(check)
            continue
        handler = domain_rules.entries.get(expression.operator)
        if handler is not None:
            handler(expression, intervals, settings)
    for check in combine(checks, memo):
        intersect(check, intervals, settings)
    if any(not torch.isfinite(value).all() for interval in intervals.values() for value in interval):
        raise ValueError('Every symbolic input needs a finite explicit domain for verification.')
    if any((low > high).any() for low, high in intervals.values()):
        raise EmptyDomain('The asserted input box is empty.')
    return {name: Bounds(low[None], high[None]) for name, (low, high) in intervals.items()}


class EmptyDomain(ValueError):
    # Report contradictory explicit input limits during domain inference.
    pass


@beartype
def couplings(specification, settings):
    # Select disjoint analytical couplings while leaving every original constraint asserted.
    pairs, used = [], set()
    for expression in leaves(specification.assertions):
        handler = coupling_rules.entries.get(expression.operator)
        if handler is None:
            continue
        pair = handler(expression, settings)
        if pair is None:
            continue
        if {pair.left, pair.right}.intersection(used):
            continue
        pairs.append(pair)
        used.update((pair.left, pair.right))
    return CoupledDomain(tuple(pairs))
