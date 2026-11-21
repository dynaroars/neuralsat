from beartype import beartype
import torch
from ..intervals.bounds import Bounds
from .selection import coordinates
from .quadratic.refine import tighten as tighten_quadratic


@beartype
def tighten(graph, values, domain, cache, settings, budget=None, *, propagate_values=True, planes=None):
    # Concretize selected cached root planes and optionally propagate the tightened intervals.
    refined = set(graph.inputs)
    for node in graph.nodes:
        for name in node.operator.refinement_inputs(node.parents):
            if name not in refined:
                values[name] = __coordinates(graph, values, name, node.name, domain, cache, settings, budget, planes)
                refined.add(name)
        if propagate_values:
            values[node.name] = node.operator.interval(*(values[name] for name in node.parents))
    return values


@beartype
def __coordinates(graph, values, name, sensitivity, domain, cache, settings, budget, planes):
    # Tighten ranked endpoints without recomputing affine planes on descendant input regions.
    reference = values[name]
    lower = reference.lower.reshape(reference.lower.shape[0], -1).clone()
    upper = reference.upper.reshape_as(lower).clone()
    positions, active = coordinates(sensitivity, cache.interval(name, reference), cache, settings)
    bank = cache.resources['clipping_planes']
    roots = cache.tensors['root_id',]
    inputs = {key: values[key] for key in bank.inputs}
    for start in range(0, positions.shape[1], settings.clipping_chunk_size):
        if budget is not None and budget.expired:
            break
        selected = positions[:, start:start+settings.clipping_chunk_size]
        objectives, ready = bank.gather(name, roots, selected, settings, budget,
                                        active[:, start:start+settings.clipping_chunk_size])
        if not ready.any():
            continue
        result = domain.minimum(objectives.wedges, inputs)+objectives.bias
        count = selected.shape[1]
        old_lower, old_upper = lower.gather(1, selected), upper.gather(1, selected)
        lower.scatter_(1, selected, torch.where(ready, torch.maximum(old_lower, result[:, :count]), old_lower))
        upper.scatter_(1, selected, torch.where(ready, torch.minimum(old_upper, -result[:, count:]), old_upper))
    if settings.clipping_quadratic and planes is not None:
        tighten_quadratic(graph, name, values, cache, positions, active, lower, upper, settings, budget, planes)
    valid = lower <= upper
    cache.tensors['infeasible',] = cache.tensors.get(('infeasible',), False) | ~valid.all(1)
    lower = torch.where(valid, lower, reference.lower.reshape_as(lower))
    upper = torch.where(valid, upper, reference.upper.reshape_as(upper))
    return Bounds.from_validated(lower.reshape_as(reference.lower), upper.reshape_as(reference.upper))
