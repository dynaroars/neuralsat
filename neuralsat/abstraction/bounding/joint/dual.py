from beartype import beartype
import torch
from .mapping import combine
from ..polynomial.form import Polynomial


@beartype
def weighted(form, multipliers):
    # Assemble one Hessian per objective from rank-one constraint factors and their shared multipliers.
    matrix = torch.einsum('bqk,bki,bkj->bqij', multipliers, form.left, form.right)
    return matrix, multipliers @ form.affine.weight, (multipliers*form.affine.bias[:, None]).sum(-1)


@beartype
def assemble(builder, objective, equalities, inequalities, constraints, parameters):
    # Combine every active constraint family before taking a single quadratic supremum.
    matrix, linear, bias = weighted(equalities, parameters['equal'])
    addition, coefficients, offset = weighted(inequalities, parameters['unequal'])
    matrix, linear, bias = matrix+addition, linear+coefficients+objective.weight, bias+offset+objective.bias
    for constraint in constraints:
        terms, offset = constraint.terms(parameters['condition', constraint.name])
        form = combine(terms, offset, builder.forms)
        # Conditions use g <= 0, so their nonnegative multipliers enter an upper-bound Lagrangian with a minus sign.
        linear, bias = linear-form.weight, bias-form.bias
    return (matrix+matrix.transpose(-1, -2))/2, linear, bias


@beartype
def support(matrix, linear, bias, box, residual, settings):
    # Apply polynomial box support and shifted quadratic support to the same combined Lagrangian.
    roundoff = max(settings.sector_roundoff, torch.finfo(matrix.dtype).eps*matrix.shape[-1])
    magnitude = bias.abs()+linear.abs().sum(-1)+matrix.abs().sum((-2, -1))+1
    polynomial = Polynomial(linear, bias, matrix).upper()+roundoff*magnitude
    polynomial = torch.where(torch.isfinite(polynomial), polynomial, torch.inf)
    curvature = torch.diag_embed(box)-matrix
    if not bool(torch.isfinite(curvature).all()):
        return polynomial
    try:
        minimum = torch.linalg.eigvalsh(curvature)[..., 0]
    except torch.linalg.LinAlgError:
        return polynomial
    shift = (settings.quadratic_slack_floor-minimum).clamp(min=0)
    gamma = box+shift[..., None]
    shifted_curvature = torch.diag_embed(gamma)-matrix
    factor, info = torch.linalg.cholesky_ex(shifted_curvature)
    if bool((info != 0).any()):
        return polynomial
    solved = torch.linalg.solve_triangular(factor, (linear-residual)[..., None], upper=False)
    # Complete the square with the computed factors and enclose both reconstruction residuals on the unit box.
    reconstructed = factor @ factor.transpose(-1, -2)
    image = (factor @ solved).squeeze(-1)
    matrix_error = (reconstructed-shifted_curvature).abs().sum((-2, -1))
    linear_error = (linear-residual-image).abs().sum(-1)
    square = solved.square().sum((-2, -1))/4
    scale = (bias.abs()+residual.abs().sum(-1)+gamma.sum(-1)+square
             +matrix.abs().sum((-2, -1))+reconstructed.abs().sum((-2, -1))
             +linear.abs().sum(-1)+image.abs().sum(-1)+1)
    quadratic = bias+residual.abs().sum(-1)+gamma.sum(-1)+square+matrix_error+linear_error+roundoff*scale
    quadratic = torch.where(torch.isfinite(quadratic), quadratic, torch.inf)
    return torch.minimum(polynomial, quadratic)
