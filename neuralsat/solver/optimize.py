from beartype import beartype
from ..language.core.expression import Expression
from ..language.specification import Specification
from ..settings import Settings
from math import isfinite
import torch
from ..common.budget import Budget
from ..compiler import lower_relaxation
from ..compiler.domains.inference import infer, EmptyDomain
from ..language.core.schema import definition
from ..common.discovery import discover
from .result import OptimizationResult
from ..search.policies import policies
from ..search.bab import run as search
from ..abstraction.representation.state.cache import BoundCache
from .tasks.optimization import OptimizationTask


@beartype
def run(expression: Expression, specification: Specification, settings: Settings,
        target: int | float | None) -> OptimizationResult:
    # Compile an optimization request, establish root bounds, and invoke branch-and-bound.
    if expression.sort != 'Real':
        raise TypeError('Optimization requires a real-valued objective.')
    if target is not None and (type(target) is bool or not isfinite(target)):
        raise ValueError('An optimization target must be finite; omit it for unrestricted tightening.')
    # Share one deadline across compilation, root tightening, and child batches.
    budget = Budget(settings.timeout)
    discover('neuralsat.compiler.lowering.handlers')
    discover('neuralsat.search.policies')
    policy = policies.resolve(settings.branch_policy)
    try:
        inputs = infer(specification, settings)
    except EmptyDomain:
        upper = torch.full((1, *expression.shape), definition(expression.operator).empty_value,
                           device=settings.device, dtype=getattr(torch, settings.dtype))
        return OptimizationResult(upper, "empty_domain", budget.elapsed, 0)
    problem = lower_relaxation(expression, specification, inputs, settings=settings)
    target = None if target is None else float(target)
    if problem.domain is not None and problem.domain.empty(inputs):
        prototype = next(iter(inputs.values())).lower
        upper = prototype.new_full((1, *expression.shape), problem.floor)
        return OptimizationResult(upper, 'empty_domain', budget.elapsed, 0)
    cache = BoundCache()
    policy.prepare(inputs, cache, settings)
    root = problem.bound(settings=settings, budget=budget, target=target, cache=cache)
    retained = root.upper.detach()
    # Intersect independent upper bounds on the same quantity.
    candidate_state = None
    for certificate in problem.certificates:
        if budget.expired or (target is not None and bool((retained < target).all())):
            break
        remaining = max(0., budget.deadline - budget.started - budget.elapsed)
        allowance = settings.timeout
        if allowance is not None:
            allowance = min(remaining, allowance * settings.sector_budget_fraction)
        local_budget = Budget(allowance)
        candidate = certificate.optimize(local_budget, settings, target, warm_state=candidate_state)
        candidate_state = candidate.state
        retained = torch.minimum(retained, candidate.upper.reshape_as(retained).clamp(min=problem.floor))
    task = OptimizationTask(problem, inputs, retained, cache, settings, budget, target)
    result = search(task, policy, settings, budget)
    return OptimizationResult(result.upperbound, result.reason, budget.elapsed, result.splits)
