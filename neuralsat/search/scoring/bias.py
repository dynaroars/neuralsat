from functools import singledispatch
from beartype import beartype
import torch
from ...abstraction.bounding.intervals.bounds import Bounds
from ...abstraction.operators import Linear, Conv2d, ConvTranspose2d, Add, Sum, BatchNorm, Affine
from ...abstraction.operators.batch import BatchLift
from ...abstraction.operators.linear.matrix import MatrixAffine
from ...abstraction.operators.arithmetic.broadcast import align


@singledispatch
@beartype
def offset(operator, output, parents):
    # Use zero local bias when an operator supplies no affine bias contribution to branching.
    return torch.zeros_like(output.lower)


@offset.register(Linear)
@offset.register(MatrixAffine)
@beartype
def linear(operator, output, parents):
    # Broadcast the linear layer's own bias to its preactivation coordinates.
    return operator.bias.expand_as(output.lower)


@offset.register(Conv2d)
@offset.register(ConvTranspose2d)
@beartype
def convolution(operator, output, parents):
    # Broadcast each convolution channel's own bias over its spatial coordinates.
    if operator.bias is None:
        return torch.zeros_like(output.lower)
    return operator.bias[None, :, None, None].expand_as(output.lower)


@offset.register(Add)
@offset.register(Sum)
@beartype
def addition(operator, output, parents):
    # Combine local affine branch biases across a graph join.
    return sum(align(*parents)).expand_as(output.lower)


@offset.register(BatchNorm)
@beartype
def normalization(operator, output, parents):
    # Match the reference heuristic's uncentered normalization bias.
    shape = (1, -1, *((1,)*(output.lower.ndim-2)))
    return operator.branch_bias_value.reshape(shape).expand_as(output.lower)


@offset.register(BatchLift)
@beartype
def lifted(operator, output, parents):
    # Preserve model-sample coordinates while computing the wrapped operation's local bias.
    merged = Bounds(output.lower.flatten(0, 1), output.upper.flatten(0, 1))
    value = offset(operator.operator, merged, tuple(parent.flatten(0, 1) for parent in parents))
    return value.reshape_as(output.lower)


@offset.register(Affine)
@beartype
def affine(operator, output, parents):
    # Recover the local affine intercept by applying its fixed map to zero inputs.
    return operator.module(*(torch.zeros_like(parent) for parent in parents)).expand_as(output.lower)
