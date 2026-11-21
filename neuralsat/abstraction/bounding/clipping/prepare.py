from beartype import beartype
import torch
from ..intervals.propagation import propagate
from ..intervals.bounds import Bounds
from ..optimization.policy import scope
from ...constraints.domains.box import BoxDomain
from .relaxed import clip_inputs
from .domain import ClippedDomain
from .refinement import tighten
from .context import initialize
from .planes import extract


@beartype
def prepare(graph, inputs, cache, settings, constraints=(), domain=None, budget=None):
    # Clip with cached root split certificates and preserve ordinary final objective support.
    if settings.clipping == 'disabled' or not constraints:
        return inputs, domain
    initialize(graph, inputs, cache, settings)
    base = BoxDomain() if domain is None else domain
    with torch.no_grad(), scope(settings):
        values = propagate(graph, inputs)
        planes = extract(graph, values, inputs, constraints, cache, settings, budget)
        if planes is None:
            return inputs, domain
        support = __support(base, planes, inputs, settings)
        if not settings.clipping_inputs:
            if settings.clipping_intermediate:
                inherited = {name: cache.restore(name) if all((side, name) in cache.tensors for side in ('lower', 'upper'))
                             else cache.interval(name, value)
                             for name, value in values.items()}
                inherited.update(inputs)
                cache.retain_intervals(tighten(graph, inherited, support, cache, settings, budget,
                                               propagate_values=False, planes=planes))
            return inputs, support if settings.clipping_final_support else base
        result = clip_inputs(inputs, planes, iterations=settings.clipping_iterations,
                             row_chunk=settings.clipping_chunk_size)
        empty = result.infeasible | ~base.feasible(result.inputs)
        cache.tensors['infeasible',] = cache.tensors.get(('infeasible',), False) | empty
        has_empty = bool(empty.any())
        clipped_inputs = __sanitize(result.inputs, inputs, empty) if has_empty else result.inputs
        # Start clean so conditional mining certificates never become clipping premises.
        values = propagate(graph, clipped_inputs)
        if has_empty:
            __restore_empty(cache, values, empty)
        if settings.clipping_intermediate:
            values = tighten(graph, values, support, cache, settings, budget, planes=planes)
        values = {name: cache.interval(name, value) for name, value in values.items()}
        cache.retain_intervals(values)
        return clipped_inputs, support if settings.clipping_final_support else base


@beartype
def __support(base, planes, inputs, settings):
    # Select box or constrained support for the current clipping mode.
    clipped = ClippedDomain(base, planes, objective_chunk=settings.clipping_chunk_size,
                            input_names=tuple(inputs))
    return {'relaxed': base, 'complete': clipped}[settings.clipping]


@beartype
def __sanitize(clipped, original, empty):
    # Restore original boxes for empty rows while their infeasibility flags await queue pruning.
    restored = {}
    for name, interval in clipped.items():
        mask = empty.reshape(-1, *((1,)*(interval.lower.ndim-1)))
        restored[name] = Bounds.from_validated(torch.where(mask, original[name].lower, interval.lower),
                                               torch.where(mask, original[name].upper, interval.upper))
    return restored


@beartype
def __restore_empty(cache, values, empty):
    # Prevent inherited endpoints from restoring arithmetically invalid empty-domain intervals.
    for name, interval in values.items():
        mask = empty.reshape(-1, *((1,)*(interval.lower.ndim-1)))
        for side in ('lower', 'upper'):
            key = (side, name)
            if key in cache.tensors:
                cache.tensors[key] = torch.where(mask, getattr(interval, side), cache.tensors[key])
