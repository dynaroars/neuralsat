from beartype import beartype
import sys
import torch
from ...language.tensor.data import constant_elements
from ...language.core.expression import Expression
from ...settings import Settings


@beartype
def tensor_value(expression: Expression, settings: Settings) -> torch.Tensor:
    # Convert a symbolic constant to the compiler's configured tensor representation.
    attributes = dict(expression.attributes)
    if 'storage_bytes' in attributes:
        if attributes.get('byteorder', sys.byteorder) != sys.byteorder:
            raise NotImplementedError('Cross-endian constant decoding is not integrated.')
        data = torch.frombuffer(bytearray(attributes['storage_bytes']), dtype=getattr(torch, attributes['source_dtype'])).clone()
        return data.reshape(expression.shape).to(device=settings.device, dtype=getattr(torch, settings.dtype))
    values = [float(item.value) for item in constant_elements(expression)]
    return torch.tensor(values, device=settings.device, dtype=getattr(torch, settings.dtype)).reshape(expression.shape)
