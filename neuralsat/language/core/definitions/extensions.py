from math import prod
import struct
from beartype import beartype
from ..schema import Operation, operations
from ..validation import Arity, Extension


@beartype
def tensor_constant(expression) -> None:
    # Validate packed tensor-constant metadata and its immutable storage representation.
    Extension(Arity(0, None))(expression)
    attributes = dict(expression.attributes)
    if 'storage_bytes' in attributes:
        from ...tensor.data import FORMATS
        storage, dtype = attributes['storage_bytes'], attributes.get('source_dtype')
        if not isinstance(storage, bytes) or dtype not in FORMATS or expression.operands:
            raise TypeError('Packed tensor constants require bytes and a known storage dtype.')
        if len(storage) != prod(expression.shape)*struct.calcsize('='+FORMATS[dtype]):
            raise ValueError('Packed tensor storage does not match its shape.')
        return
    if len(expression.operands) != prod(expression.shape):
        raise ValueError('Constant data must match its shape.')
    if any(value.operator != 'constant' or value.shape or value.sort != expression.sort for value in expression.operands):
        raise TypeError('Tensor constants require scalar constants of one sort.')


operations.register('tensor_constant')(Operation('Real', tensor_constant))
operations.register('reshape', 'all', 'any', 'count', 'sum', 'argmax', 'bitcast', 'isfinite')(
    Operation('Real', Extension(Arity(1, 1))))
operations.register('matmul', 'gather', 'warp_affine', 'bitxor')(Operation('Real', Extension(Arity(2, 2))))
operations.register('where')(Operation('Real', Extension(Arity(3, 3))))
operations.register('index', 'concat', 'stack', 'network', 'network_map')(Operation('Real', Extension(Arity(1, None))))
