from beartype import beartype
import sys

from ..core.expression import Expression, constant
from .node import node


@beartype
def tensor_constant(value: object) -> Expression:
    # Pack concrete tensor values into immutable storage with explicit dtype and shape.
    attributes = {}
    if type(value).__module__.startswith('torch'):
        import torch
        if not isinstance(value, torch.Tensor) or value.layout != torch.strided or value.is_complex() or value.is_quantized:
            raise TypeError('Only dense, real, nonquantized PyTorch tensors are supported.')
        snapshot = value.detach().cpu().contiguous().clone()
        shape = tuple(snapshot.shape)
        attributes['source_dtype'] = str(snapshot.dtype).removeprefix('torch.')
        from .data import FORMATS
        if attributes['source_dtype'] not in FORMATS:
            raise TypeError('This PyTorch storage dtype is not supported.')
        if snapshot.is_floating_point() and not torch.isfinite(snapshot).all().item():
            raise ValueError('Numeric constant tensors must be finite.')
        attributes['storage_bytes'] = bytes(snapshot.untyped_storage())
        attributes['byteorder'] = sys.byteorder
        sort = 'Bool' if snapshot.dtype == torch.bool else 'Real'
        return node('tensor_constant', (), shape, sort=sort, **attributes)
    else:
        shape, values = __flatten(value)
        sort = values[0].sort if values else 'Real'
        if sort == 'Real' and values and all(item.operator == 'constant' and item.value.denominator == 1
                                             and -(2**63) <= item.value < 2**63 for item in values):
            attributes['dtype'] = 'int64'
    if any(item.sort != sort or item.operator != 'constant' for item in values):
        raise TypeError('Tensor data must contain concrete constants of one sort.')
    return node('tensor_constant', tuple(values), shape, sort=sort, **attributes)


@beartype
def __flatten(value: object) -> tuple[tuple[int, ...], list[Expression]]:
    # Flatten nested constant values while validating a consistent tensor shape.
    if not isinstance(value, (tuple, list)):
        scalar = constant(value)
        if scalar.shape:
            raise TypeError('Nested data must contain scalar constants.')
        return (), [scalar]
    children = [__flatten(item) for item in value]
    child_shape = children[0][0] if children else ()
    if any(shape != child_shape for shape, _ in children):
        raise ValueError('Tensor constants cannot be ragged.')
    return (len(value), *child_shape), [item for _, items in children for item in items]
