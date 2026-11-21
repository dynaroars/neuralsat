from beartype import beartype
import torch
from ...constraints.affine.base import Constraint
from ...representation.state.cache import BoundCache
from ..intervals.propagation import propagate


@beartype
def restrict(context, candidates, literals):
    # Rebuild downstream intervals after imposing closed phase regions and their split inequalities.
    cache = BoundCache()
    cache.retain_intervals(context.bounds)
    prototype = next(iter(context.bounds.values())).lower
    batch, count = prototype.shape[0], len(literals)
    coefficients = {}
    for slot, (identities, coordinates, sign) in enumerate(literals):
        for index, node in enumerate(candidates.nodes):
            name = node.parents[0]
            selected = identities == index
            value = context.bounds[name]
            coordinate = torch.where(selected, coordinates, 0)
            rows = torch.arange(batch, device=prototype.device)
            key = ('lower', name) if sign > 0 else ('upper', name)
            endpoint = cache.tensors[key].clone().reshape(batch, -1)
            current = endpoint[rows, coordinate]
            restricted = current.clamp(min=0) if sign > 0 else current.clamp(max=0)
            endpoint[rows, coordinate] = torch.where(selected, restricted, current)
            cache.tensors[key] = endpoint.reshape_as(value.lower)
            terms = coefficients.setdefault(name, value.lower.new_zeros((batch, count, *value.lower.shape[1:])))
            terms.reshape(batch, count, -1)[rows, slot, coordinate] += -sign*selected.to(prototype.dtype)
    values = propagate(context.graph, {name: context.bounds[name] for name in context.graph.inputs}, cache)
    split = Constraint('__mining_case', coefficients, prototype.new_zeros((batch, count)))
    return values, split, cache.tensors.get(('infeasible',), torch.zeros(batch, device=prototype.device, dtype=torch.bool))


@beartype
def certify(context, candidates, literals, iterations):
    # Bound all objective rows on each forced phase case with the ordinary shared optimizer.
    values, split, empty = restrict(context, candidates, literals)
    result = context.bound(bounds=values, extra=(split,), iterations=iterations)
    return torch.where(empty[:, None], torch.inf, result.lower), empty
