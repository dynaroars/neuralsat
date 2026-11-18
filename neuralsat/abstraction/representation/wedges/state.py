from functools import singledispatch
from beartype import beartype
import torch
from .sparse import SparseWedge


@singledispatch
def dense(value):
    # Materialize coefficient values in the dense tensor representation.
    return value


@dense.register(SparseWedge)
def __dense_sparse(value):
    # Materialize sparse coefficients as a dense tensor when required.
    return value.dense()


@singledispatch
def detach(value):
    # Clone coefficient state through its registered representation adapter.
    return value.detach()


@detach.register(SparseWedge)
@beartype
def __detach_sparse(value: SparseWedge) -> SparseWedge:
    # Clone sparse coefficient values without retaining their autograd history.
    return SparseWedge(value.tensor.detach(), value.feature_shape)


@singledispatch
def retain(current, best, mask):
    # Retain improved coefficient entries through the registered representation adapter.
    best = dense(best)
    shape = (*mask.shape, *((1,)*(current.ndim-mask.ndim)))
    return torch.where(mask.reshape(shape), current.detach(), best)


@retain.register(SparseWedge)
@beartype
def __retain_sparse(current: SparseWedge, best, mask: torch.Tensor) -> SparseWedge | torch.Tensor:
    # Select sparse coefficient values using per-subproblem and per-objective improvement masks.
    if not isinstance(best, SparseWedge):
        return retain(current.dense(), dense(best), mask)
    selection = mask.reshape(*mask.shape, *((1,)*(2-mask.ndim))).expand(current.shape[:2])
    left, right = current.tensor.indices(), best.tensor.indices()
    left_values = current.tensor.values().detach()*selection[left[0], left[1]]
    right_values = best.tensor.values()*(~selection[right[0], right[1]])
    indices, values = torch.cat((left, right), 1), torch.cat((left_values, right_values))
    return SparseWedge(torch.sparse_coo_tensor(indices, values, current.tensor.shape), current.feature_shape)
