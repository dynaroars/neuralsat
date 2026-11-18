from beartype import beartype
import torch
from ....abstraction.operators import Conv2d
from ....abstraction.operators.batch import BatchLift
from ..context import Context
from ..registry import register


@register('Conv', (1, 11, 22))
@beartype
def convolution(context: Context) -> None:
    # Propagate convolution geometry through the corresponding graph representation.
    context.attributes_only('strides', 'dilations', 'pads', 'auto_pad', 'group', 'kernel_shape')
    attributes, weight = context.attributes, context.constant(1)
    if weight.ndim != 4:
        raise NotImplementedError('This convolution handler supports two spatial dimensions.')
    pads = tuple(attributes.get('pads', (0, 0, 0, 0)))
    if pads[:2] != pads[2:] or attributes.get('auto_pad', b'NOTSET') != b'NOTSET':
        raise NotImplementedError('This convolution handler requires explicit symmetric padding.')
    if tuple(attributes.get('kernel_shape', weight.shape[2:])) != tuple(weight.shape[2:]):
        raise ValueError('Convolution kernel metadata disagrees with its weights.')
    groups = attributes.get('group', 1)
    has_bias = len(context.node.input)>2 and bool(context.node.input[2])
    module = torch.nn.Conv2d(weight.shape[1]*groups, weight.shape[0], weight.shape[2:],
                             stride=attributes.get('strides', (1, 1)), padding=pads[:2],
                             dilation=attributes.get('dilations', (1, 1)), groups=groups,
                             bias=has_bias).to(device=weight.device, dtype=weight.dtype)
    module.weight = torch.nn.Parameter(weight, requires_grad=False)
    if has_bias:
        module.bias = torch.nn.Parameter(context.constant(2), requires_grad=False)
    context.builder.emit(tuple(context.node.output), (context.input(0),), module, (BatchLift(Conv2d(module)),))
