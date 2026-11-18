from math import prod
from beartype import beartype
import torch
from ....abstraction.operators import Affine
from ....abstraction.operators.batch import Samplewise
from ..context import Context
from ..registry import register


@beartype
class Flatten(torch.nn.Module):
    # Execute ONNX flattening around its declared axis.
    def __init__(self, axis: int):
        # Store the ONNX axis separating the two flattened dimensions.
        super().__init__()
        self.axis = axis

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        # Collapse dimensions on each side of the declared ONNX axis.
        if not -value.ndim <= self.axis <= value.ndim:
            raise ValueError('Flatten axis is outside the input rank.')
        axis = self.axis % value.ndim if self.axis < 0 else self.axis
        return value.reshape(prod(value.shape[:axis]), prod(value.shape[axis:]))


@beartype
class Reshape(torch.nn.Module):
    # Execute ONNX reshape semantics using the imported target dimensions.
    def __init__(self, shape: tuple[int, ...], allowzero: bool):
        # Store the imported target dimensions and the ONNX zero-dimension convention.
        super().__init__()
        if shape.count(-1) > 1 or any(size < -1 for size in shape):
            raise ValueError('Reshape permits at most one inferred dimension.')
        if allowzero and 0 in shape and -1 in shape:
            raise ValueError('Reshape cannot combine literal zero and inferred dimensions.')
        self.shape, self.allowzero = shape, allowzero

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        # Reshape concrete tensor features according to the stored target dimensions.
        shape = tuple(value.shape[index] if size == 0 and not self.allowzero else size
                      for index, size in enumerate(self.shape))
        return value.reshape(shape)


@register('Flatten', (1, 9, 11, 13, 21, 23, 24, 25))
@beartype
def flatten(context: Context) -> None:
    # Adapt a flatten operation while retaining its declared dimensions.
    context.attributes_only('axis')
    module = Flatten(context.attributes.get('axis', 1))
    context.builder.emit(tuple(context.node.output), (context.input(0),), module, (Affine(Samplewise(module), Samplewise(module)),))


@register('Reshape', (5, 13, 14, 19, 21, 23, 24, 25))
@beartype
def reshape(context: Context) -> None:
    # Lower the requested shape transformation without changing the element order.
    context.attributes_only('allowzero')
    shape = context.constant(1)
    if shape.dtype != torch.int64 or shape.ndim != 1:
        raise TypeError('Reshape requires a rank-one int64 shape tensor.')
    module = Reshape(tuple(shape.tolist()), bool(context.attributes.get('allowzero', 0)))
    context.builder.emit(tuple(context.node.output), (context.input(0),), module, (Affine(Samplewise(module), Samplewise(module)),))
