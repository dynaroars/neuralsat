from beartype import beartype
from collections.abc import Iterator
import struct
import sys

from ..core.expression import Expression, constant


FORMATS = {'bool': '?', 'uint8': 'B', 'int8': 'b', 'int16': 'h', 'int32': 'i', 'int64': 'q',
           'float16': 'e', 'float32': 'f', 'float64': 'd', 'bfloat16': 'H'}


@beartype
def constant_elements(expression: Expression) -> Iterator[Expression]:
    # Decode stored tensor constants as exact scalar expressions.
    if expression.operator == 'constant':
        yield expression
        return
    if expression.operator != 'tensor_constant':
        raise TypeError('Expected a concrete scalar or tensor constant.')
    attributes = dict(expression.attributes)
    if 'storage_bytes' not in attributes:
        yield from expression.operands
        return
    dtype = attributes['source_dtype']
    order = '<' if attributes.get('byteorder', sys.byteorder) == 'little' else '>'
    for (value,) in struct.iter_unpack(order + FORMATS[dtype], attributes['storage_bytes']):
        if dtype == 'bfloat16':
            value = struct.unpack('!f', struct.pack('!I', value << 16))[0]
        yield constant(value)
