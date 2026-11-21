from functools import reduce
from beartype import beartype
import torch
from .form import Cell, Form
from .registry import rules, atom


@rules.register('matmul')
@beartype
def matmul(extractor, expression):
    # Extract constant matrix products into exact affine rows with NumPy-style vector broadcasting.
    left, right = (extractor(value) for value in expression.operands)
    x, y = __indices(left.shape, right.shape)
    cells = []
    count = torch.Size(expression.shape).numel()
    for a, b in zip(x.reshape(count, x.shape[-1]), y.reshape(count, y.shape[-1]), strict=True):
        pairs = tuple((left.cells[i], right.cells[j]) for i, j in zip(a.tolist(), b.tolist(), strict=True))
        if any(first.terms and second.terms for first, second in pairs):
            return atom(extractor, expression)
        cells.append(reduce(Cell.plus, (__product(first, second) for first, second in pairs), Cell()))
    return Form(expression.shape, tuple(cells))


@beartype
def __indices(left, right):
    # Align contraction coordinates without introducing a solver batch or rounding exact coefficients.
    x = torch.arange(torch.Size(left).numel()).reshape(left)
    y = torch.arange(torch.Size(right).numel()).reshape(right)
    if len(left) == 1:
        x = x.unsqueeze(0)
    if len(right) == 1:
        y = y.unsqueeze(-1)
    x, y = torch.broadcast_tensors(x.unsqueeze(-1), y.unsqueeze(-3))
    return x.transpose(-1, -2), y.transpose(-1, -2)


@beartype
def __product(left, right):
    # Scale the symbolic factor by its exact constant partner.
    if right.terms:
        return right.scaled(left.offset)
    return left.scaled(right.offset)
