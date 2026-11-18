from functools import singledispatch
import torch
from ...abstraction.representation.wedges.sparse import SparseWedge


@singledispatch
def rows(value, count):
    # Reject coefficient representations without an explicit sparse-row conversion.
    raise TypeError(f'Unsupported leaf coefficient representation: {type(value).__name__}.')


@rows.register(torch.Tensor)
def __dense(value, count):
    # Extract only nonzero entries from a dense local affine coefficient chunk.
    flat = value.detach().reshape(count, -1)
    coordinates = flat.nonzero()
    return __group(coordinates.cpu().tolist(), flat[coordinates[:, 0], coordinates[:, 1]].cpu().tolist(), count)


@rows.register(SparseWedge)
def __sparse(value, count):
    # Transfer sparse local coefficients without allocating a dense convolution matrix.
    tensor = value.tensor.coalesce()
    return __group(tensor.indices()[1:].T.cpu().tolist(), tensor.values().detach().cpu().tolist(), count)


def __group(coordinates, values, count):
    # Group coordinate coefficients by their output-equation row.
    result = [[] for _ in range(count)]
    for (row, coordinate), value in zip(coordinates, values, strict=True):
        if value:
            result[row].append((coordinate, value))
    return result
