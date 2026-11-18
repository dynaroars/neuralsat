from ....bounding.propagation.affine import mix
from beartype import beartype
from functools import singledispatch
from math import prod
import torch
import torch.nn.functional as functional
from ....operators import Add, Conv2d, ReLU, Scale
from ....operators.batch import BatchLift
from ....bounding.optimization.policy import current
from ...slopes.view import materialize as slope_tensor
from .coefficients import PatchWedge
from .geometry import gather, masked


@singledispatch
@beartype
def backward(operator, wedge, inputs, slope):
    # Fall back to the operator's established dense rule when no local patch rule is registered.
    return operator.backward(wedge.dense(), inputs, slope_tensor(slope))


@backward.register(Conv2d)
@beartype
def convolution(operator, wedge, inputs, slope):
    # Propagate local receptive fields with grouped CUDA transposed convolution and exact padding masks.
    source = inputs[0].lower
    batch, rows = wedge.shape[:2]
    height = (wedge.coefficients.shape[-2]-1)*operator.stride[0]+(operator.weight.shape[-2]-1)*operator.dilation[0]+1
    width = (wedge.coefficients.shape[-1]-1)*operator.stride[1]+(operator.weight.shape[-1]-1)*operator.dilation[1]+1
    local_bytes = batch*rows*source.shape[1]*height*width*wedge.coefficients.element_size()
    dense_bytes = batch*rows*prod(source.shape[1:])*wedge.coefficients.element_size()
    if local_bytes >= dense_bytes or local_bytes > current().patch_max_bytes:
        return operator.backward(wedge.dense(), inputs, slope_tensor(slope))
    coefficients = masked(wedge.coefficients, wedge.origins, wedge.feature_shape)
    parent = functional.conv_transpose2d(coefficients.flatten(0, 1), operator.weight, stride=operator.stride,
                                         dilation=operator.dilation, groups=operator.groups)
    origins = wedge.origins*wedge.origins.new_tensor(operator.stride)-wedge.origins.new_tensor(operator.padding)
    features = tuple(source.shape[1:])
    parent = masked(parent.reshape(batch, rows, *parent.shape[1:]), origins, features)
    bias = coefficients.new_zeros((batch, rows))
    if operator.bias is not None:
        bias = (coefficients*operator.bias[None, None, :, None, None]).flatten(2).sum(-1)
    return (PatchWedge(parent, origins, features),), bias


@backward.register(ReLU)
@beartype
def rectifier(operator, wedge, inputs, slope):
    # Apply the same stable slopes and unstable relaxation planes to gathered local coordinates.
    lower, upper = gather(inputs[0].lower, wedge), gather(inputs[0].upper, wedge)
    unstable = (lower < 0) & (upper > 0)
    chord = torch.where(unstable, upper/torch.where(unstable, upper-lower, 1.), (lower >= 0).to(lower.dtype))
    slope = (upper > -lower).to(lower.dtype) if slope is None else gather(slope, wedge, True).clamp(0, 1)
    slope = torch.where(unstable, slope, (lower >= 0).to(lower.dtype))
    intercept = torch.where(unstable, -lower*chord, 0.)
    coefficients = masked(wedge.coefficients, wedge.origins, wedge.feature_shape)
    output, bias = mix(coefficients, slope, chord, upper_bias=intercept, axes=tuple(range(2, coefficients.ndim)))
    result = PatchWedge(output, wedge.origins, wedge.feature_shape)
    return (result,), bias


@backward.register(Scale)
@beartype
def scale(operator, wedge, inputs, slope):
    # Preserve patch geometry under fixed scalar multiplication.
    return (PatchWedge(wedge.coefficients*operator.factor, wedge.origins, wedge.feature_shape),), wedge.new_zeros(wedge.shape[:2])


@backward.register(BatchLift)
@beartype
def lifted(operator, wedge, inputs, slope):
    # Reuse the batch adapter's registered merge and restore operations for local patches.
    return operator.backward(wedge, inputs, slope)


@backward.register(Add)
@beartype
def addition(operator, wedge, inputs, slope):
    # Preserve local geometry on both inputs of a matching-shape sum.
    return (wedge, wedge), wedge.new_zeros(wedge.shape[:2])
