from beartype import beartype
import torch
from ..dispatch import propagate, concretize
from ..state import dense, detach, retain
from ..batch import merge, restore
from .coefficients import PatchWedge
from .rules import backward


@propagate.register(PatchWedge)
@beartype
def propagate_patch(wedge, operator, inputs, slope):
    # Dispatch local coefficient propagation through registered operator capabilities.
    return backward(operator, wedge, inputs, slope)


@concretize.register(PatchWedge)
@beartype
def concretize_patch(wedge, bounds):
    # Minimize patch coefficients without constructing a dense global matrix.
    return wedge.minimum(bounds)


@dense.register(PatchWedge)
@beartype
def dense_patch(wedge):
    # Materialize patch coefficients for a consumer that requires a dense tensor.
    return wedge.dense()


@detach.register(PatchWedge)
@beartype
def detach_patch(wedge):
    # Preserve patch geometry while releasing coefficient autograd history.
    return PatchWedge(wedge.coefficients.detach(), wedge.origins, wedge.feature_shape)


@retain.register(PatchWedge)
@beartype
def retain_patch(current, best, mask):
    # Retain matching certificate rows and their spatial origins without losing local storage.
    if not isinstance(best, PatchWedge) or current.coefficients.shape != best.coefficients.shape or current.feature_shape != best.feature_shape:
        return retain(current.dense(), dense(best), mask)
    selected = mask.reshape(*mask.shape, *((1,)*(2-mask.ndim))).expand(current.shape[:2])
    coefficient_mask = selected.reshape(*selected.shape, *((1,)*(current.coefficients.ndim-2)))
    return PatchWedge(torch.where(coefficient_mask, current.coefficients.detach(), best.coefficients),
                      torch.where(selected[:, :, None], current.origins, best.origins), current.feature_shape)


@merge.register(PatchWedge)
@beartype
def merge_patch(wedge):
    # Fold model samples into verification batches while preserving each sample's local origins.
    if len(wedge.feature_shape) < 4:
        return merge(wedge.dense())
    batch, rows, samples = wedge.shape[:3]
    coefficients = wedge.coefficients.transpose(1, 2).flatten(0, 1)
    origins = wedge.origins[:, None].expand(batch, samples, rows, 2).flatten(0, 1)
    return PatchWedge(coefficients, origins, wedge.feature_shape[1:])


@restore.register(PatchWedge)
@beartype
def restore_patch(wedge, batch, size):
    # Restore sample axes after samplewise operations preserve identical geometry across those samples.
    origins = wedge.origins.reshape(batch, size, *wedge.origins.shape[1:])
    if size > 1 and not torch.equal(origins, origins[:, :1].expand_as(origins)):
        return restore(wedge.dense(), batch, size)
    coefficients = wedge.coefficients.reshape(batch, size, *wedge.coefficients.shape[1:]).transpose(1, 2)
    return PatchWedge(coefficients, origins[:, 0], (size, *wedge.feature_shape))
