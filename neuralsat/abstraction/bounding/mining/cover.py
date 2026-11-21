from dataclasses import replace
from beartype import beartype
import torch
from ...constraints.affine.score import identity
from ...representation.state.cache import BoundCache
from ..intervals.bounds import Bounds
from ..intervals.propagation import propagate


@beartype
def bisect(inputs):
    # Bisect the widest input coordinate independently in every verification domain.
    names = tuple(inputs)
    widths = torch.cat([(value.upper-value.lower).reshape(value.lower.shape[0], -1) for value in inputs.values()], 1)
    chosen = widths.argmax(1)
    children = []
    for upper_half in (False, True):
        child, offset = {}, 0
        for name in names:
            value = inputs[name]
            lower, upper = value.lower.reshape(value.lower.shape[0], -1).clone(), value.upper.reshape(value.upper.shape[0], -1).clone()
            local = chosen-offset
            selected = (local >= 0) & (local < lower.shape[1])
            coordinate = local.clamp(0, lower.shape[1]-1)
            rows = torch.arange(lower.shape[0], device=lower.device)
            middle = lower[rows, coordinate]+(upper[rows, coordinate]-lower[rows, coordinate])/2
            endpoint = lower if upper_half else upper
            endpoint[rows, coordinate] = torch.where(selected, middle, endpoint[rows, coordinate])
            child[name] = Bounds(lower.reshape_as(value.lower), upper.reshape_as(value.upper))
            offset += lower.shape[1]
        children.append(child)
    return children


@beartype
def certify(context, objectives, baseline=None):
    # Minimize hidden expressions over a complete input partition without assuming output predicates.
    root = context.bound(objectives=objectives, constraints=(), score=identity,
                         iterations=context.settings.mining_case_iterations).lower
    inputs = {name: context.bounds[name] for name in context.graph.inputs}
    cover = [inputs]
    for _ in range(context.settings.mining_cover_depth):
        cover = [child for parent in cover for child in bisect(parent)]
    lower = torch.full_like(root, torch.inf)
    relative = torch.full_like(root, torch.inf)
    excluded = torch.full_like(root, torch.inf)
    for region in cover:
        if context.expired:
            return root, root, root, torch.full_like(root, torch.inf)
        cache = BoundCache()
        cache.retain_intervals(context.bounds)
        values = propagate(context.graph, region, cache)
        result = context.bound(bounds=values, objectives=objectives, constraints=(), score=identity,
                               iterations=context.settings.mining_case_iterations)
        empty = cache.tensors.get(('infeasible',), torch.zeros(root.shape[0], device=root.device, dtype=torch.bool))
        lower = torch.minimum(lower, torch.where(empty[:, None], torch.inf, result.lower))
        discharged = empty[:, None]
        if baseline is not None and context.settings.mining_relative and not context.expired:
            objective = context.bound(bounds=values, iterations=context.settings.mining_case_iterations)
            safe = objective.lower > baseline+context.settings.mining_tolerance
            excluded = torch.minimum(excluded, torch.where(safe & ~empty[:, None], objective.lower, torch.inf))
            discharged = discharged | safe
        relative = torch.minimum(relative, torch.where(discharged, torch.inf, result.lower))
    return root, torch.maximum(root, lower), torch.maximum(root, relative), excluded
