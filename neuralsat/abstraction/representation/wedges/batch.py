from functools import singledispatch
from beartype import beartype
import torch
from .sparse import SparseWedge
from ..slopes.view import SlopeView
from ..slopes.features import FeatureSlopeView


@singledispatch
def merge(value):
    # Fold model and verification batch axes through the registered wedge adapter.
    raise TypeError(f'Cannot merge batches of {type(value).__name__}.')


@merge.register(torch.Tensor)
@beartype
def __merge_dense(value: torch.Tensor) -> torch.Tensor:
    # Fold the model batch into the verification batch for dense coefficients.
    return value.transpose(1, 2).flatten(0, 1)


@merge.register(SparseWedge)
@beartype
def __merge_sparse(value: SparseWedge) -> SparseWedge:
    # Fold the model batch into the verification batch for sparse coefficients.
    batch, rows, size, *features = value.shape
    if size == 1:
        return SparseWedge(value.tensor, tuple(features))
    width = value.tensor.shape[-1]//size
    indices = value.tensor.indices()
    merged = torch.stack((indices[0]*size+indices[2]//width, indices[1], indices[2]%width))
    tensor = torch.sparse_coo_tensor(merged, value.tensor.values(), (batch*size, rows, width))
    return SparseWedge(tensor, tuple(features))


@singledispatch
def restore(value, batch: int, size: int):
    # Restore model and verification batch axes through the registered wedge adapter.
    raise TypeError(f'Cannot restore batches of {type(value).__name__}.')


@restore.register(torch.Tensor)
@beartype
def __restore_dense(value: torch.Tensor, batch: int, size: int) -> torch.Tensor:
    # Restore separate model and verification batch axes in dense coefficients.
    return value.reshape(batch, size, *value.shape[1:]).transpose(1, 2)


@restore.register(SparseWedge)
@beartype
def __restore_sparse(value: SparseWedge, batch: int, size: int) -> SparseWedge:
    # Restore separate model and verification batch axes in sparse coefficients.
    if size == 1:
        return SparseWedge(value.tensor, (size, *value.feature_shape))
    indices = value.tensor.indices()
    width = value.tensor.shape[-1]
    restored = torch.stack((indices[0]//size, indices[1], (indices[0]%size)*width+indices[2]))
    tensor = torch.sparse_coo_tensor(restored, value.tensor.values(), (batch, value.shape[1], size*width))
    return SparseWedge(tensor, (size, *value.feature_shape))


@restore.register(type(None))
def __restore_none(value, batch: int, size: int):
    # Preserve the absence of relaxation parameters during batch restoration.
    return None


@merge.register(SlopeView)
@beartype
def __merge_slope(value: SlopeView) -> SlopeView:
    # Fold model samples into the compact bank while preserving its selected objective rows.
    return SlopeView(merge(value.bank), value.rows)


@merge.register(FeatureSlopeView)
@beartype
def __merge_features(value: FeatureSlopeView) -> FeatureSlopeView:
    # Fold model batches through source-coordinate offsets without padding compact parameter banks.
    return value.merge()
