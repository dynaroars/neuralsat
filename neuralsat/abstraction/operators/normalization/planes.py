from beartype import beartype
import torch
from ....settings import DEFAULTS
from .bounds import layernorm_intervals


@beartype
def tie_weight(left, right):
    # Compute interpolation weights for near-tied normalization bounds.
    scale = (left.abs()+right.abs())*DEFAULTS.layernorm_tie_band
    safe = torch.where(scale > 0, scale, 1.)
    return ((left-right)/safe).clamp(-0.5, 0.5)+0.5


@beartype
def compose(kappa, beta, gamma, sign, reciprocal, square, epsilon):
    # Combine intermediate affine planes into a bound on the composed normalization expression.
    kl, bl, ku, bu = reciprocal
    a_low, c_low, a_high, c_high = square
    slope = torch.where(beta*sign >= 0, kl, ku)
    offset = torch.where(beta*sign >= 0, bl, bu)
    coefficient = beta*slope
    chosen = torch.where((coefficient*sign >= 0)[..., None], a_low[..., None, :], a_high[..., None, :])
    constant = torch.where(coefficient*sign >= 0, c_low, c_high)
    width = kappa.shape[-1]
    eye = torch.eye(width, device=kappa.device, dtype=kappa.dtype)
    matrix = eye*kappa[..., :, None]+coefficient[..., :, None]*chosen/width
    bias = gamma+beta*offset+coefficient*(epsilon+constant)
    return matrix-matrix.mean(-1, keepdim=True), bias


@beartype
def layernorm_planes(lower, upper, epsilon):
    # Construct backward affine planes for the LayerNorm transformation.
    center, low, high, vl, vu, rl, ru, _, _ = layernorm_intervals(lower, upper, epsilon)
    middle, width = (vl+vu)/2, vu-vl
    kl = -0.5*middle.pow(-1.5)
    bl = middle.rsqrt()-kl*middle
    ku = torch.where(width > 0, (rl-ru)/torch.where(width > 0, width, 1.), kl)
    bu = ru-ku*vl
    square = (2*center, -center.square().mean(-1, keepdim=True), low+high, -(low*high).mean(-1, keepdim=True))
    rm = (rl+ru)/2
    lam = tie_weight(rl*center+low*rm-low*rl, ru*center+high*rm-high*ru)
    mu = tie_weight(rl*center+high*rm-high*rl, ru*center+low*rm-low*ru)
    lower_k, lower_b = compose(lam*rl+(1-lam)*ru, lam*low+(1-lam)*high,
                               -lam*low*rl-(1-lam)*high*ru, 1, (kl,bl,ku,bu), square, epsilon)
    upper_k, upper_b = compose(mu*ru+(1-mu)*rl, mu*low+(1-mu)*high,
                               -mu*low*ru-(1-mu)*high*rl, -1, (kl,bl,ku,bu), square, epsilon)
    return lower_k, lower_b, upper_k, upper_b
