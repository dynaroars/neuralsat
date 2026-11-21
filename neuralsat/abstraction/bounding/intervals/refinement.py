from beartype import beartype
import torch
from dataclasses import replace
from ..optimization.optimizer import optimize
from .initial import evaluate as initial_bound
from ....settings import DEFAULTS, Settings
from .bounds import Bounds
from ...representation.state.cache import BoundCache
from ...representation.graph.structure import Graph
from .propagation import propagate
from .policies import policies as interval_policies
from ...representation.wedges.identity import coordinate_objective
from ..providers.selection import requests, shareable
from ...constraints.domains.box import BoxDomain
from ....common.budget import Budget
from ..clipping.capture import begin as capture_root


@beartype
def refine(graph: Graph, inputs: dict[str, Bounds], settings: Settings = DEFAULTS, *,
           domain: BoxDomain | None = None, budget: Budget | None = None, constraints: tuple = (),
           cache: BoundCache | None = None) -> dict[str, Bounds]:
    # Tighten requested preactivations before propagating their consumer intervals.
    cache = BoundCache() if cache is None else cache
    capture = capture_root(graph, inputs, cache, settings, constraints, domain)
    constraints = tuple(value for value in constraints if getattr(value, "scope", None) is None)
    if settings.mining_intermediate:
        from ...constraints.hidden.region import from_cache
        inherited = propagate(graph, inputs, cache)
        constraints += from_cache(graph, inherited, cache)
    if ('refined',) in cache.tensors and not settings.refine_children:
        values = interval_policies.resolve(settings.child_interval_policy).intervals(graph, inputs, cache)
        cache.retain_intervals(values)
        return values
    values = propagate(graph, inputs, cache)
    shared = (not constraints and settings.intermediate_iterations == 0 and not settings.refine_children and next(iter(inputs.values())).lower.shape[0] > 1
              and not bool(cache.tensors.get(('infeasible',), torch.tensor(False)).any())
              and shareable(BoxDomain() if domain is None else domain)
              and all(torch.equal(value.lower, value.lower[:1].expand_as(value.lower))
                      and torch.equal(value.upper, value.upper[:1].expand_as(value.upper)) for value in values.values()))
    batch = next(iter(inputs.values())).lower.shape[0]
    if capture is not None:
        capture.shared = shared
    working = cache
    if shared:
        values = {name: Bounds(value.lower[:1], value.upper[:1]) for name, value in values.items()}
        working = BoundCache({key: value[:1] for key, value in cache.tensors.items()})
        working.tensors['infeasible',] = torch.zeros(1, device=next(iter(inputs.values())).lower.device, dtype=torch.bool)
    positions = requests(graph, values)
    # Tighten each requested preactivation once before updating its consumers.
    refined = set(graph.inputs)
    for node in graph.nodes:
        for name in node.operator.refinement_inputs(node.parents):
            if name in refined:
                continue
            values[name] = __tighten(graph, values, name, positions[name], settings, domain, budget, constraints, working, capture)
            refined.add(name)
        values[node.name] = working.interval(node.name, node.operator.interval(*(values[name] for name in node.parents)))
    if shared:
        values = {name: Bounds(value.lower.expand(batch, *value.lower.shape[1:]),
                              value.upper.expand(batch, *value.upper.shape[1:])) for name, value in values.items()}
        cache.tensors['infeasible',] = cache.tensors.get(('infeasible',), torch.zeros(batch, device=working.tensors['infeasible',].device, dtype=torch.bool)) | working.tensors['infeasible',].expand(batch)
    cache.retain_intervals(values)
    prototype = next(iter(inputs.values())).lower
    cache.tensors['refined',] = torch.ones(prototype.shape[0], device=prototype.device, dtype=torch.bool)
    if capture is not None:
        capture.finish(values)
    return values


@beartype
def __tighten(graph: Graph, values: dict[str, Bounds], name: str, positions: torch.Tensor, settings: Settings, domain, budget, constraints, cache, capture=None) -> Bounds:
    # Tighten interval endpoints with chunked positive and negative identity objectives.
    chunk_size = settings.intermediate_chunk_size
    reference = values[name]
    batch = reference.lower.shape[0]
    lower, upper = reference.lower.unsqueeze(-1).flatten(1).clone(), reference.upper.unsqueeze(-1).flatten(1).clone()
    for start in range(0, positions.numel(), chunk_size):
        if budget is not None and budget.expired:
            break
        selected = positions[start:start+chunk_size]
        count = selected.numel()
        # Bound positive and negative identity rows together to recover both endpoints.
        joint = coordinate_objective(reference, selected, settings)
        configured = replace(settings, slope_iterations=settings.intermediate_iterations, hidden_mining='disabled')
        objective = ('intermediate', name, tuple(selected.tolist()))
        warm = cache.state(objective)
        if settings.intermediate_iterations == 0 and not settings.refine_children and warm is None and not constraints:
            certificate = initial_bound(graph, values, {name: joint}, configured, domain)
            if capture is not None:
                capture.publish(name, selected, certificate)
            result = certificate.lower
        else:
            optimized = optimize(graph, values, {name: joint}, constraints, settings=configured, domain=domain,
                                 budget=budget, warm_state=warm)
            if settings.refine_children:
                cache.retain(objective, optimized)
            result = optimized.lower
        low, high = result[:, :count], -result[:, count:]
        # Intersect refined endpoints with the existing interval.
        lower[:, selected] = torch.maximum(lower[:, selected], low)
        upper[:, selected] = torch.minimum(upper[:, selected], high)
    valid = lower <= upper
    lower = torch.where(valid, lower, reference.lower.reshape(batch, -1))
    upper = torch.where(valid, upper, reference.upper.reshape(batch, -1))
    return Bounds(lower.reshape_as(reference.lower), upper.reshape_as(reference.upper))
