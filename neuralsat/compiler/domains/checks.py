from beartype import beartype
import torch
from .views import InputPredicate


@beartype
def combine(checks, memo=None):
    # Consolidate exact input predicates into one vector operation per input and comparison relation.
    checks = tuple(checks)
    versions = () if memo is None else tuple(check.indices._version for check in checks)
    cached = None if memo is None else memo.groups.get(checks, versions)
    if cached is not None:
        return cached[1]
    groups = {}
    for check in checks:
        groups.setdefault((check.name, check.relation), []).append(check)
    result = tuple(InputPredicate(name, torch.cat([check.indices.flatten() for check in group]),
                                tuple(value for check in group for value in check.values), relation,
                                enclosures=None if memo is None else memo.enclosures)
                 for (name, relation), group in groups.items())
    return result if memo is None else memo.groups.put(checks, result, versions)


@beartype
def intersect(check, intervals, settings):
    # Apply grouped exact input bounds with one scatter reduction for each affected endpoint.
    lower, upper = intervals[check.name]
    indices, floor, ceiling = check.working(lower)
    endpoints = {'lower': floor, 'upper': ceiling}
    actions = {'<': ((upper, 'upper', 'amin'),), '<=': ((upper, 'upper', 'amin'),),
               '>': ((lower, 'lower', 'amax'),), '>=': ((lower, 'lower', 'amax'),),
               '=': ((lower, 'lower', 'amax'), (upper, 'upper', 'amin'))}
    for target, side, reduction in actions[check.relation]:
        limits = endpoints[side]
        target.flatten().scatter_reduce_(0, indices, limits, reduce=reduction, include_self=True)
