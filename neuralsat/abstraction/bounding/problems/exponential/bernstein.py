from functools import cache
from math import comb
import torch
from beartype import beartype
from .....settings import Settings


@cache
@beartype
def grid(degree: int, dimension: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    # Construct the interpolation grid used by the Bernstein conversion.
    with torch.inference_mode(False):
        axis = torch.linspace(-1, 1, degree+1, device=device, dtype=dtype)
        return torch.cartesian_prod(*(axis for _ in range(dimension))).reshape(-1, dimension)


@cache
@beartype
def transform(degree: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    # Construct the coefficient transform for Bernstein enclosure calculations.
    values = [[sum(comb(k, j)*2.**j*(-1.)**(k-j)*comb(i, j)/comb(degree, j)
                   for j in range(min(i, k)+1)) for k in range(degree+1)] for i in range(degree+1)]
    with torch.inference_mode(False):
        return torch.tensor(values, device=device, dtype=dtype)


@beartype
def coefficients(polynomial: torch.Tensor, dimension: int, settings: Settings) -> tuple[torch.Tensor, torch.Tensor]:
    # Convert polynomial values into coefficients for Bernstein enclosure calculations.
    degree = polynomial.shape[-1]-1
    matrix = transform(degree, polynomial.device, polynomial.dtype)
    output, absolute = polynomial, polynomial.abs()
    for axis in range(polynomial.ndim-dimension, polynomial.ndim):
        output = (output.movedim(axis, -1)@matrix.T).movedim(-1, axis)
        absolute = (absolute.movedim(axis, -1)@matrix.abs().T).movedim(-1, axis)
    output, absolute = output.flatten(-dimension), absolute.flatten(-dimension)
    error = settings.fused_bernstein_roundoff*torch.finfo(output.dtype).eps*(1+absolute.amax(-1))
    return output, error


@beartype
def initial_parameters(polynomial: torch.Tensor, dimension: int, mask: torch.Tensor) -> torch.Tensor:
    # Initialize fused-relaxation parameters from the supplied polynomial enclosure.
    zero = (0,)*dimension
    slopes, entries = [], []
    for i in range(dimension):
        index = list(zero)
        index[i] += 1
        slopes.append(polynomial[(..., *index)])
        row = []
        for j in range(dimension):
            index[j] += 1
            row.append(polynomial[(..., *index)]*(1. if i == j else 0.5))
            index[j] -= 1
        entries.append(torch.stack(row, -1))
    matrix = torch.stack(entries, -2)
    scale = matrix.abs().amax((-2, -1))
    scale = torch.where(scale == 0, torch.ones_like(scale), scale)
    values, vectors = torch.linalg.eigh(matrix/scale[..., None, None])
    factors = (values.clamp(min=0)*scale[..., None]).sqrt()[..., :, None]*vectors.transpose(-1, -2)
    slopes = torch.stack(slopes, -1)*mask[:, None]
    shifts = torch.zeros_like(slopes)
    return torch.cat((slopes, factors.flatten(-2), shifts), -1)


@beartype
def square_coefficients(factors: torch.Tensor, shifts: torch.Tensor, nodes: torch.Tensor, degree: int) -> torch.Tensor:
    # Expand the square of a polynomial into the enclosure's coefficient layout.
    dimension, shape = shifts.shape[-1], shifts.shape[:-1]
    factors, shifts = factors.reshape(-1, dimension, dimension), shifts.reshape(-1, dimension)
    values = (torch.einsum('bij,nj->bni', factors, nodes)+shifts[:, None]).square().sum(-1)
    values = values-factors.square().sum(1)@((1-nodes.square())/(degree-1)).T
    return values.reshape(*shape, nodes.shape[0])
