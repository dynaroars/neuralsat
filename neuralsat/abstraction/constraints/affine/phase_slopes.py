from beartype import beartype
from functools import singledispatch
import torch
from ...operators.activation.relu import ReLU
from ...operators.activation.prelu import PReLU
from ...operators.batch import BatchLift


@singledispatch
@beartype
def negative_slope(operator, reference):
    # Exclude operators without a registered exact affine negative phase.
    return None


@negative_slope.register(ReLU)
@beartype
def __relu(operator, reference):
    # Represent the inactive rectifier as a zero-slope affine piece.
    return reference.new_zeros(()).expand_as(reference)


@negative_slope.register(PReLU)
@beartype
def __prelu(operator, reference):
    # Broadcast learned negative slopes over verification batches and spatial coordinates.
    slope = torch.as_tensor(operator.slope, device=reference.device, dtype=reference.dtype)
    shape = (1,)*reference.ndim if slope.numel() == 1 else (1, -1, *((1,)*(reference.ndim-2)))
    return slope.reshape(shape).expand_as(reference)


@negative_slope.register(BatchLift)
@beartype
def __lifted(operator, reference):
    # Preserve model-sample axes while resolving the wrapped operator's affine phase.
    batch, samples = reference.shape[:2]
    merged = reference.reshape(batch*samples, *reference.shape[2:])
    slope = negative_slope(operator.operator, merged)
    return None if slope is None else slope.reshape_as(reference)
