from beartype import beartype
import torch
from .....settings import Settings
from .....common.budget import Budget
from .forms import Forms


@beartype
def upper(forms: Forms, settings: Settings, budget: Budget | None) -> torch.Tensor:
    # Bound both objective signs with free ReLU multipliers and nonnegative inequality multipliers.
    objective = torch.cat((forms.objective, -forms.objective), 1)
    offset = torch.cat((forms.objective_offset, -forms.objective_offset), 1)
    batch, rows, _ = objective.shape
    with torch.enable_grad():
        unequal = objective.new_zeros(batch, rows, forms.inequality_linear.shape[1], requires_grad=True)
        best, seed = __warm(forms, objective, offset, unequal, settings, budget)
        with torch.no_grad():
            unequal.copy_(seed)
        linear, _ = __affine(forms, objective, offset, unequal)
        equal = objective.new_zeros(batch, rows, forms.equality_linear.shape[1], requires_grad=True)
        box = (linear.abs()/2).clamp(min=settings.quadratic_slack_floor).detach().requires_grad_()
        parameters = (equal, unequal, box)
        optimizer = torch.optim.Adam(parameters, lr=settings.quadratic_learning_rate)
        for _ in range(settings.quadratic_iterations):
            if budget is not None and budget.expired:
                break
            value = __certificate(forms, objective, offset, equal, unequal, box, settings)
            finite = torch.isfinite(value)
            best = torch.minimum(best, torch.where(finite, value.detach(), best))
            if not bool(finite.all()) or not __step(value, parameters, optimizer):
                break
            with torch.no_grad():
                unequal.clamp_(min=0)
                box.clamp_(min=0)
    return best.detach()


@beartype
def __affine(forms, objective, offset, unequal):
    # Add affine constraints that are nonnegative at every feasible execution.
    return (objective+unequal @ forms.inequality_linear,
            offset+(unequal*forms.inequality_offset[:, None]).sum(-1))


@beartype
def __warm(forms, objective, offset, unequal, settings, budget):
    # Warm-start the quadratic dual with the best affine box certificate.
    optimizer = torch.optim.Adam((unequal,), lr=settings.quadratic_learning_rate)
    best = objective.abs().sum(-1)+offset
    seed = unequal.detach().clone()
    for _ in range(settings.quadratic_iterations):
        if budget is not None and budget.expired:
            break
        linear, bias = __affine(forms, objective, offset, unequal)
        value = bias+linear.abs().sum(-1)
        improved = torch.isfinite(value) & (value < best)
        best = torch.where(improved, value.detach(), best)
        seed = torch.where(improved[..., None], unequal.detach(), seed)
        if not __step(value, (unequal,), optimizer):
            break
        with torch.no_grad():
            unequal.clamp_(min=0)
    return best, seed


@beartype
def __step(value, parameters, optimizer):
    # Advance Adam only when all multiplier gradients are finite.
    optimizer.zero_grad(set_to_none=True)
    value.sum().backward()
    if any(not torch.isfinite(parameter.grad).all() for parameter in parameters):
        return False
    optimizer.step()
    return True


@beartype
def __certificate(forms, objective, offset, equal, unequal, box, settings):
    # Maximize the concave Lagrangian after adding nonnegative box-curvature multipliers.
    matrix = torch.einsum('brn,bnij->brij', equal, forms.equality_quadratic)
    matrix = (matrix+matrix.transpose(-1, -2))/2
    linear, constant = __affine(forms, objective, offset, unequal)
    linear = linear+equal @ forms.equality_linear
    constant = constant+(equal*forms.equality_offset[:, None]).sum(-1)
    curvature = torch.diag_embed(box)-matrix
    if not bool(torch.isfinite(curvature).all()):
        return torch.full_like(offset, torch.inf)
    try:
        minimum = torch.linalg.eigvalsh(curvature.detach())[..., 0]
    except torch.linalg.LinAlgError:
        return torch.full_like(offset, torch.inf)
    # Shift box multipliers until the negative Hessian is positive definite.
    shift = (settings.quadratic_slack_floor-minimum).clamp(min=0)
    gamma = box+shift[..., None]
    factor, info = torch.linalg.cholesky_ex(torch.diag_embed(gamma)-matrix)
    if bool((info != 0).any()):
        return torch.full_like(offset, torch.inf)
    transformed = torch.linalg.solve_triangular(factor, linear[..., None], upper=False)
    return constant+gamma.sum(-1)+transformed.square().sum((-2, -1))/4
