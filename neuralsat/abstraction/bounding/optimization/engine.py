from beartype import beartype
from collections.abc import Callable
from dataclasses import dataclass
import torch
from ....settings import DEFAULTS, Settings
from ..propagation.crown import BoundResult, backward
from ...representation.state.relaxation import BoundState, restore_parameters
from .parameters import initialize, project
from ....common.budget import Budget
from ...constraints.domains.box import BoxDomain
from ...constraints.affine.score import identity
from ..providers import FixedBounds, JointBounds
from ...representation.state.result import detached, retained
from .starts import policies as start_policies


@beartype
@dataclass
class OptimizedBound:
    # Retain an optimized bound, its best parameters, and its improvement history.
    result: BoundResult
    state: BoundState
    history: tuple[torch.Tensor, ...]


@beartype
def optimize(graph, bounds, objectives, constraints=(), *, warm_state: BoundState | None = None,
             settings: Settings = DEFAULTS, domain: BoxDomain | None = None,
             budget: Budget | None = None, stop=None, active: torch.Tensor | Callable | None = None, score=identity,
             joint_inputs: dict | None = None) -> OptimizedBound:
    # Keep only ancestors that contribute to an objective or constraint.
    required = set(objectives)
    for constraint in constraints:
        required.update(constraint.nodes)
    graph = graph.ancestors(required)
    prototype = next(iter(objectives.values()))
    batch, rows = prototype.shape[:2]
    state = initialize(graph, bounds, rows, settings)
    for constraint in constraints:
        state.beta[constraint.name] = prototype.new_zeros((batch, rows, constraint.rhs.shape[1]))
    initial = state.detached()
    # Restore parent parameters before optimizing the child bounds.
    if warm_state is not None:
        restore_parameters(state.slope, warm_state.slope, present=warm_state.slope_present)
        restore_parameters(state.beta, warm_state.beta, resize=True)
    provider = FixedBounds(bounds)
    if joint_inputs is not None and warm_state is None and settings.optimize_intermediate:
        provider = JointBounds(graph, bounds, joint_inputs, settings, domain, budget)
    parameters = list(state.slope.values()) + list(state.beta.values()) + provider.parameters
    for value in parameters:
        value.requires_grad_(True)
    rate = settings.slope_learning_rate if warm_state is None else settings.branch_learning_rate
    iterations = settings.slope_iterations if warm_state is None else settings.branch_iterations
    history = []
    best = state.detached()
    with torch.no_grad():
        best_result = detached(backward(graph, bounds, objectives, state, constraints, domain=domain))
        best_lower = score(best_result.lower, state).detach()
        if warm_state is not None:
            fresh_result = backward(graph, bounds, objectives, initial, constraints, domain=domain)
            fresh = score(fresh_result.lower, initial).detach()
            improved = fresh > best_lower
            best_result = retained(fresh_result, best_result, improved)
            __retain(best.slope, initial.slope, improved)
            __retain(best.beta, initial.beta, improved)
            best_lower = torch.maximum(best_lower, fresh)
            start_policies.resolve(settings.optimization_start)(state, best)
    if not parameters or not iterations:
        with torch.no_grad():
            current_bounds = provider.evaluate()
            if current_bounds is not bounds:
                refined = backward(graph, current_bounds, objectives, state, constraints, domain=domain)
                refined_lower = score(refined.lower, state)
                improved = refined_lower > best_lower
                best_result = retained(refined, best_result, improved)
                best_lower = torch.maximum(best_lower, refined_lower)
        provider.publish()
        return OptimizedBound(best_result, best, (best_lower,))
    optimizer = torch.optim.Adam(parameters, lr=rate)
    for iteration in range(iterations):
        if stop is not None and stop(best_lower):
            break
        if budget is not None and budget.expired:
            break
        optimizer.zero_grad(set_to_none=True)
        updating = iteration+1 < iterations
        with torch.set_grad_enabled(updating):
            current_bounds = provider.evaluate()
            result = backward(graph, current_bounds, objectives, state, constraints, domain=domain)
            measured = score(result.lower, state)
        with torch.no_grad():
            improved = measured > best_lower
            best_result = retained(result, best_result, improved)
            __retain(best.slope, state.slope, improved)
            __retain(best.beta, state.beta, improved)
            best_lower = torch.maximum(best_lower, measured.detach())
            history.append(best_lower.clone())
        if not updating or not result.lower.requires_grad:
            break
        if stop is not None and stop(best_lower):
            break
        if budget is not None and budget.expired:
            break
        mask = active(best_lower) if callable(active) else active
        loss = measured if mask is None else torch.where(mask, measured, 0.)
        (-loss.sum()).backward()
        optimizer.step()
        with torch.no_grad():
            project(graph, state)
            provider.project()
        for group in optimizer.param_groups:
            group['lr'] *= settings.learning_rate_decay
    provider.publish()
    return OptimizedBound(best_result, best, tuple(history))


@beartype
def __retain(target: dict, source: dict, improved: torch.Tensor) -> None:
    # Copy improved parameter entries using the subproblem and objective mask.
    for name, value in source.items():
        # Broadcast each improvement decision over its relaxation parameters.
        mask = improved.reshape(*improved.shape, *((1,) * (value.ndim - improved.ndim)))
        target[name].copy_(torch.where(mask, value, target[name]))
