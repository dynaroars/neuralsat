from beartype import beartype
import torch


@beartype
def initialize(objective, equalities, inequalities, constraints, cache, output, settings):
    # Restore independent per-objective multipliers without reusing a parent's scalar certificate on a changed domain.
    batch, rows, width = objective.weight.shape
    parameters = {
        'equal': objective.weight.new_zeros(batch, rows, equalities.affine.bias.shape[1]),
        'unequal': objective.weight.new_zeros(batch, rows, inequalities.affine.bias.shape[1]),
        'box': objective.weight.detach().abs()/2,
        'residual': objective.weight.new_zeros(batch, rows, width),
    }
    for constraint in constraints:
        parameters['condition', constraint.name] = objective.weight.new_zeros(batch, rows, constraint.rhs.shape[1])
    present = cache.tensors.get(('optimized', ('joint', output)), objective.bias.new_zeros(batch, 1)).bool()
    for name, value in parameters.items():
        saved = cache.tensors.get(('beta', ('joint', output), name))
        if saved is not None and saved.shape[:2] == value.shape[:2]:
            count = min(saved.shape[-1], value.shape[-1])
            value[..., :count].copy_(torch.where(present[..., None], saved[..., :count], value[..., :count]))
        value.requires_grad_(True)
    return parameters


@beartype
def project(parameters):
    # Keep equality and affine-residual coefficients free and all inequality multipliers nonnegative.
    with torch.no_grad():
        for name, value in parameters.items():
            if name not in ('equal', 'residual'):
                value.clamp_(min=0)


@beartype
def retain(saved, parameters, improved):
    # Keep a coherent multiplier tuple for each improved objective rather than mixing optimization iterates.
    for name, value in parameters.items():
        saved[name] = torch.where(improved[..., None], value.detach(), saved[name])
