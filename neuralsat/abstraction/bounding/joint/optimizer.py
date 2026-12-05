from beartype import beartype
import torch
from .dual import assemble, support
from .parameters import initialize, project, retain


@beartype
def optimize(builder, objective, constraints, baseline, settings, budget, cache, output):
    # Optimize all lifted constraint multipliers in one Adam loop while preserving the preceding bound.
    equalities, inequalities = builder.bank.packed()
    parameters = initialize(objective, equalities, inequalities, constraints, cache, output, settings)
    saved = {name: value.detach().clone() for name, value in parameters.items()}
    best = baseline.detach().clone()
    candidate_best = torch.full_like(best, torch.inf)
    optimizer = torch.optim.Adam(list(parameters.values()), lr=settings.joint_learning_rate)
    marker = ('optimized', ('joint', output))
    warm = marker in cache.tensors and bool(cache.tensors[marker].all())
    iterations = settings.joint_branch_iterations if warm else settings.joint_iterations
    for iteration in range(iterations+1):
        if budget is not None and budget.expired:
            break
        optimizer.zero_grad(set_to_none=True)
        matrix, linear, bias = assemble(builder, objective, equalities, inequalities, constraints, parameters)
        value = support(matrix, linear, bias, parameters['box'], parameters['residual'], settings)
        finite = torch.isfinite(value)
        improved = finite & (value.detach() < candidate_best)
        retain(saved, parameters, improved)
        candidate_best = torch.where(improved, value.detach(), candidate_best)
        best = torch.minimum(best, candidate_best)
        if iteration == iterations or not bool(finite.all()) or not value.requires_grad:
            break
        value.sum().backward()
        gradients = [value.grad for value in parameters.values() if value.grad is not None]
        if any(not bool(torch.isfinite(gradient).all()) for gradient in gradients):
            break
        optimizer.step()
        project(parameters)
    for name, value in saved.items():
        cache.tensors['beta', ('joint', output), name] = value
    cache.tensors[marker] = best.new_ones(best.shape[0], 1)
    cache.resources['joint_families', output] = tuple(builder.bank.families)
    return best
