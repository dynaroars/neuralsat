from beartype import beartype
import torch
from ...bounding.relational.sector import spectral


@beartype
def support(diagonal, cross, linear, constant, distributions, extras, slacks, settings):
    # Maximize a concave quadratic after adding nonnegative box multipliers through block Schur elimination.
    widths = [value.shape[-1] for value in linear]
    rhs = torch.cat(linear, -1)
    fill = rhs.new_zeros(rhs.shape[0], 0, rhs.shape[-1])
    value = constant
    gammas = [None]*len(widths)
    for index in reversed(range(1, len(widths))):
        width = widths[index]
        previous, last = fill[..., :-width], fill[..., -width:]
        base = diagonal[index] - last.transpose(-1, -2) @ last
        off = cross[index] - last.transpose(-1, -2) @ previous
        p = distributions[index]
        residual = base + torch.diag_embed(extras[index])
        scaled = residual / p[:, :, None].sqrt() / p[:, None, :].sqrt()
        deficit = (-torch.linalg.eigvalsh((scaled+scaled.transpose(-1, -2))/2)[..., 0]).clamp(min=0)
        gamma = extras[index]+((deficit+settings.quadratic_pivot_floor)/slacks[index])[:, None]*p
        pivot = base+torch.diag_embed(gamma)
        chol = torch.linalg.cholesky((pivot+pivot.transpose(-1, -2))/2)
        transformed = torch.linalg.solve_triangular(chol, rhs[..., -width:, None], upper=False)
        solved = torch.linalg.solve_triangular(chol.transpose(-1, -2), transformed, upper=True)
        rhs = rhs[..., :-width] - (off.transpose(-1, -2) @ solved).squeeze(-1)
        fill = torch.cat((previous, torch.linalg.solve_triangular(chol, off, upper=False)), -2)
        value = value+gamma.sum(-1)+transformed.square().sum((-2, -1))/4
        gammas[index] = gamma
    # Use Woodbury support so the input dimension does not require a dense input Hessian.
    p = distributions[0]
    if fill.shape[-2] == 0:
        gamma = rhs.abs()/2+extras[0]+settings.quadratic_pivot_floor
        value = value+gamma.sum(-1)+(rhs.square()/gamma).sum(-1)/4
    else:
        eigenvalue = spectral(fill/p[:, None].sqrt(), settings).square()
        gamma = extras[0]+((eigenvalue+settings.quadratic_pivot_floor)/slacks[0])[:, None]*p
        normalized = fill/gamma[:, None].sqrt()
        identity = torch.eye(fill.shape[-2], device=fill.device, dtype=fill.dtype)
        pivot = identity-normalized @ normalized.transpose(-1, -2)
        chol = torch.linalg.cholesky((pivot+pivot.transpose(-1, -2))/2)
        transformed = torch.linalg.solve_triangular(chol, fill @ (rhs/gamma)[..., None], upper=False)
        value = value+gamma.sum(-1)+((rhs.square()/gamma).sum(-1)+transformed.square().sum((-2, -1)))/4
    gammas[0] = gamma
    return value, tuple(gammas)
