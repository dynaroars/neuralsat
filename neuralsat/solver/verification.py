from beartype import beartype
import torch
from ..common.budget import Budget
from ..common.discovery import discover
from ..compiler.verification.clauses import groups, CompilationTimeout
from ..compiler.verification.packing import pack
from ..search.policies import policies
from ..search.bab import run as search
from .result import VerificationResult
from .tasks.verification import VerificationTask


@beartype
def run(specification, settings):
    # Compile compatible Boolean cases into batched margins and solve them through the shared BaB engine.
    budget = Budget(settings.timeout)
    discover('neuralsat.compiler.lowering.handlers')
    discover('neuralsat.search.policies')
    policy = policies.resolve(settings.branch_policy)
    lower = torch.tensor(torch.inf, device=settings.device, dtype=getattr(torch, settings.dtype))
    splits, unknown, reason = 0, False, 'complete'
    try:
        for clauses in groups(specification, settings, budget):
            if budget.expired:
                return VerificationResult('unknown', 'timeout', None, lower.new_tensor(-torch.inf), budget.elapsed, splits)
            problem, inputs, cache = pack(clauses, settings)
            task = VerificationTask(problem, inputs, settings, budget, policy, cache)
            result = search(task, policy, settings, budget, splits)
            splits = result.splits
            if result.status == 'sat':
                return VerificationResult('sat', result.reason, result.assignment, lower.new_tensor(-torch.inf), budget.elapsed, splits)
            lower = torch.minimum(lower, result.lowerbound)
            if result.status == 'unknown':
                unknown, reason = True, result.reason
    except CompilationTimeout:
        return VerificationResult('unknown', 'timeout', None, lower.new_tensor(-torch.inf), budget.elapsed, splits)
    return VerificationResult('unknown' if unknown else 'unsat', reason, None, lower, budget.elapsed, splits)
