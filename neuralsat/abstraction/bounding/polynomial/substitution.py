from beartype import beartype
import torch
from .form import Polynomial


@beartype
def substitute(form: Polynomial, coefficients: torch.Tensor, first: torch.Tensor, second: torch.Tensor,
               error: torch.Tensor, width: int) -> Polynomial:
    # Substitute polynomial envelopes and bound discarded degrees and residual errors.
    batch, rows, previous, pieces = coefficients.shape
    linear_coefficients = (form.linear[..., None] * coefficients).flatten(-2)
    missing = torch.full_like(first, -1)
    linear_indices = torch.stack((first, second, missing, missing), -1).flatten(0, 1)
    i, j = torch.triu_indices(previous, previous, device=form.linear.device)
    quadratic = form.matrix[..., i, j] * torch.where(i == j, 1., 2.)
    left, right = coefficients[..., i, :], coefficients[..., j, :]
    products = (quadratic[..., None, None] * left[..., :, None] * right[..., None, :]).flatten(-3)
    a = first[i, :, None].expand(-1, -1, pieces)
    b = second[i, :, None].expand_as(a)
    c = first[j, None, :].expand_as(a)
    d = second[j, None, :].expand_as(a)
    product_indices = torch.stack((a, b, c, d), -1).flatten(0, 2)
    indices = torch.cat((linear_indices, product_indices))
    values = torch.cat((linear_coefficients, products), -1)
    degree = (indices >= 0).sum(-1)
    ordered = torch.where(indices >= 0, indices, width).sort(-1).values
    first_index, second_index = ordered[:, 0].clamp(max=width-1), ordered[:, 1].clamp(max=width-1)
    bias = form.bias + (values * (degree == 0)).sum(-1)
    linear = values.new_zeros(batch, rows, width).scatter_add(-1, first_index.expand_as(values), values * (degree == 1))
    positions = (first_index * width + second_index).expand_as(values)
    matrix = values.new_zeros(batch, rows, width * width).scatter_add(-1, positions, values * (degree == 2))
    matrix = matrix.reshape(batch, rows, width, width)
    matrix = (matrix + matrix.transpose(-1, -2)) / 2
    even = (degree == 4) & (ordered[:, 0] == ordered[:, 1]) & (ordered[:, 2] == ordered[:, 3])
    discarded = torch.where(even, values.clamp(min=0), values.abs()) * (degree > 2)
    bias = bias + discarded.sum(-1)
    constant = (coefficients * (first < 0)[None, None]).sum(-1)
    radius = (coefficients.abs() * (first >= 0)[None, None]).sum(-1)
    gradient = form.linear + 2 * torch.einsum('bsij,bsj->bsi', form.matrix, constant)
    spread = 2 * torch.einsum('bsij,bsj->bsi', form.matrix.abs(), radius)
    bias = bias + ((gradient.abs() + spread) * error).sum(-1)
    bias = bias + torch.einsum('bsi,bsij,bsj->bs', error, form.matrix.abs(), error)
    return Polynomial(linear, bias, matrix)
