from beartype import beartype
from time import monotonic
import torch
from ....common.budget import Budget
from ....settings import Settings
from ...representation.state.cache import BoundCache
from ...representation.graph.structure import Graph
from ...constraints.affine.base import Condition
from ...constraints.domains.box import BoxDomain
from ..intervals.bounds import Bounds
from .bank import CapacityError
from .graph import LiftedGraph
from .domains import contribute as domain_constraints
from .optimizer import optimize
from .selection import select


@beartype
def tighten(graph: Graph, values: dict[str, Bounds], output: str, constraints: tuple[Condition, ...],
            domain: BoxDomain | None, baseline: torch.Tensor, settings: Settings,
            budget: Budget | None, cache: BoundCache) -> torch.Tensor:
    # Run the requested joint relaxation in bounded-size subproblem batches without changing CROWN's wedges.
    if not settings.joint_enabled or not settings.joint_iterations:
        return baseline
    remaining = None if budget is None else max(0., budget.deadline-monotonic())
    allowance = None if remaining is None else remaining*settings.joint_budget_fraction
    local_budget = Budget(allowance)
    result = baseline.detach().clone()
    incoming = {key: value for key, value in cache.tensors.items()
                if len(key) > 1 and key[0] in ('beta', 'optimized') and key[1] == ('joint', output)}
    batch, rows = baseline.shape[0], baseline[0].numel()
    indices = torch.arange(batch, device=baseline.device)
    for selected in indices.split(settings.joint_batch_size):
        if local_budget.expired:
            break
        dtype = getattr(torch, settings.sector_dtype)
        local = {name: value.select(selected) for name, value in values.items()}
        state = BoundCache({key: value[selected] for key, value in incoming.items()}, cache.resources)
        scoped = tuple(select(condition, selected, batch, dtype) for condition in constraints)
        try:
            builder = LiftedGraph(graph, local, settings)
            memory = selected.numel()*rows*builder.width*builder.width*torch.empty((), dtype=dtype).element_size()*settings.joint_working_factor
            if memory > settings.joint_max_bytes:
                raise CapacityError('Joint objective Hessians exceed their configured memory budget.')
            domain_constraints(domain or BoxDomain(), builder)
            objective = builder.forms[output]
            with torch.enable_grad():
                upper = optimize(builder, objective, scoped, result[selected].reshape(-1, rows).to(dtype),
                                 settings, local_budget, state, output)
        except (CapacityError, NotImplementedError) as error:
            cache.resources['joint_skip', output] = str(error)
            continue
        rounded = upper.to(baseline)
        rounded = torch.where(rounded.to(dtype) < upper, torch.nextafter(rounded, torch.full_like(rounded, torch.inf)), rounded)
        result[selected] = rounded.reshape_as(result[selected])
        for key, value in state.tensors.items():
            if len(key) < 2 or key[0] not in ('beta', 'optimized') or key[1] != ('joint', output):
                continue
            shape = (batch, *value.shape[1:])
            if key not in cache.tensors or cache.tensors[key].shape != shape:
                cache.tensors[key] = value.new_zeros(shape)
            cache.tensors[key][selected] = value.detach()
    return torch.minimum(result, baseline)
