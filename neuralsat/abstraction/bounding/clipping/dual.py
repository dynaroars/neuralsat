from beartype import beartype
import torch
from ..intervals.support import center_radius, terms


@beartype
def coordinate_multiplier(objective, coefficient, centered_bias, radius):
    # Select the exact nonnegative coordinate maximizer from the dual objective's finite breakpoints.
    with torch.no_grad():
        a, q, r = coefficient[:, None], objective.detach(), radius[:, None]
        safe = torch.where(a != 0, a, torch.ones_like(a))
        turning = -q/safe
        valid = (a != 0) & (turning > 0) & torch.isfinite(turning)
        points, order = torch.where(valid, turning, torch.inf).sort(dim=-1)
        weights = torch.where(valid, 2*a.abs()*r, torch.zeros_like(q)).gather(-1, order)
        sign = torch.where(q != 0, q.sign(), a.sign())
        derivative = centered_bias[:, None]-(sign*a*r).sum(-1)
        crossings = weights.cumsum(-1) >= derivative[:, :, None]
        first = crossings.to(torch.int64).argmax(-1, keepdim=True)
        selected = points.gather(-1, first).squeeze(-1)
        last = torch.where(torch.isfinite(points), points, torch.zeros_like(points)).amax(-1)
        selected = torch.where(crossings.any(-1), selected, last)
        return torch.where((derivative > 0) & torch.isfinite(selected), selected, torch.zeros_like(selected))


@beartype
def dual_coefficients(objective, matrix, bias, lower, upper):
    # Build differentiable dual coefficients after one detached coordinate sweep over halfspaces.
    center, radius = center_radius(lower, upper)
    current, intercept = objective, objective.new_zeros(objective.shape[:2])
    for row in range(matrix.shape[1]):
        coefficient, constant = matrix[:, row], bias[:, row]
        centered = (coefficient*center).sum(-1)+constant
        multiplier = coordinate_multiplier(current, coefficient.detach(), centered.detach(), radius.detach())
        current = current+multiplier[:, :, None]*coefficient[:, None]
        intercept = intercept+multiplier*constant[:, None]
    return current, intercept


@beartype
def constrained_minimum(objective, matrix, bias, lower, upper):
    # Evaluate the selected nonnegative dual certificate over the independent input box.
    current, intercept = dual_coefficients(objective, matrix, bias, lower, upper)
    return terms(current, lower[:, None], upper[:, None]).sum(-1)+intercept
