from beartype import beartype
import torch
from ....common.registry import Registry
from ..context import Context
from ..registry import register
from ..tensors import tensor

decoders = Registry('ONNX constant attribute')


@decoders.register('value')
@beartype
def tensor_attribute(value, context: Context) -> torch.Tensor:
    # Decode an ONNX tensor-valued constant attribute.
    return tensor(value, context.builder.settings)


@decoders.register('value_float', 'value_floats')
@beartype
def floating_attribute(value, context: Context) -> torch.Tensor:
    # Decode a floating-point ONNX constant attribute.
    settings = context.builder.settings
    return torch.tensor(value, device=settings.device, dtype=getattr(torch, settings.dtype))


@decoders.register('value_int', 'value_ints')
@beartype
def integer_attribute(value, context: Context) -> torch.Tensor:
    # Decode an integer ONNX constant attribute without converting it to floating point.
    return torch.tensor(value, device=context.builder.settings.device, dtype=torch.int64)


@register('Constant', (1, 9, 11, 12, 13, 19, 21, 23, 24, 25))
@beartype
def constant(context: Context) -> None:
    # Decode the selected ONNX constant attribute and bind its declared output name.
    if len(context.attributes) != 1 or len(context.node.output) != 1:
        raise ValueError('Constant requires one value attribute and one output.')
    name, value = next(iter(context.attributes.items()))
    context.builder.constant(context.node.output[0], decoders.resolve(name)(value, context))
