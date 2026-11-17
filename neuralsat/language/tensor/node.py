from math import prod

from ..expression import Expression


EXTENSIONS = frozenset({'tensor_constant', 'index', 'reshape', 'concat', 'stack', 'matmul',
                        'all', 'any', 'count', 'sum', 'argmax', 'where', 'network', 'network_map',
                        'gather', 'warp_affine', 'bitcast', 'bitxor', 'isfinite'})


def node(operator: str, operands: tuple[Expression, ...], shape: tuple[int, ...],
         *, sort: str = 'Real', **attributes: object) -> Expression:
    return Expression(operator, operands, sort=sort, shape=shape, attributes=tuple(attributes.items()))


def validate_extension(expression: Expression) -> bool:
    if expression.operator not in EXTENSIONS:
        return False
    if expression.value is not None or expression.literal is not None:
        raise ValueError('Extended operations cannot carry scalar literal values.')
    if any(not isinstance(value, Expression) for value in expression.operands):
        raise TypeError('Every operand must be an Expression.')
    unary = {'reshape', 'all', 'any', 'count', 'sum', 'argmax', 'bitcast', 'isfinite'}
    binary = {'matmul', 'gather', 'warp_affine', 'bitxor'}
    expected = 1 if expression.operator in unary else 2 if expression.operator in binary else 3 if expression.operator == 'where' else None
    if expected is not None and len(expression.operands) != expected:
        raise ValueError(f'{expression.operator} requires {expected} operands.')
    if expression.operator in ('index', 'concat', 'stack', 'network', 'network_map') and not expression.operands:
        raise ValueError(f'{expression.operator} requires operands.')
    if expression.operator == 'tensor_constant':
        attributes = dict(expression.attributes)
        if 'storage_bytes' in attributes:
            from .data import FORMATS
            import struct
            storage = attributes['storage_bytes']
            dtype = attributes.get('source_dtype')
            if not isinstance(storage, bytes) or dtype not in FORMATS or expression.operands:
                raise TypeError('Packed tensor constants require bytes and a known storage dtype.')
            if len(storage) != prod(expression.shape) * struct.calcsize('=' + FORMATS[dtype]):
                raise ValueError('Packed tensor storage does not match its shape.')
            return True
        if len(expression.operands) != prod(expression.shape):
            raise ValueError('Constant data must match its shape.')
        if any(value.operator != 'constant' or value.shape or value.sort != expression.sort
               for value in expression.operands):
            raise TypeError('Tensor constants require scalar constants of one sort.')
    return True
