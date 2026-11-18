from beartype import beartype
from ...core.expression import Expression, constant
from ...tensor.node import node


WIDTHS = {'float16': 16, 'bfloat16': 16, 'float32': 32, 'float64': 64,
          'int8': 8, 'uint8': 8, 'int16': 16, 'int32': 32, 'int64': 64}


@beartype
def Bits(value: object, *, dtype: str) -> Expression:
    # Construct the bit representation of a value with explicit storage semantics.
    expression = constant(value)
    if expression.sort != 'Real' or dtype not in WIDTHS:
        raise ValueError('Bits requires a numeric value and a supported storage dtype.')
    declared = dict(expression.attributes).get('dtype', dict(expression.attributes).get('source_dtype', 'real'))
    if declared != dtype:
        raise TypeError('Bits requires a value already declared in the requested storage dtype; no implicit cast.')
    return node('bitcast', (expression,), (*expression.shape, WIDTHS[dtype]), sort='Bool',
                direction='encode', storage_dtype=dtype, bit_order='least_significant_first', dtype='bool')


@beartype
def FromBits(bits: object, *, dtype: str) -> Expression:
    # Construct a typed value from its symbolic bit representation.
    expression = constant(bits)
    if dtype not in WIDTHS or expression.sort != 'Bool' or not expression.shape or expression.shape[-1] != WIDTHS[dtype]:
        raise ValueError('FromBits requires a Boolean final axis matching the storage width.')
    return node('bitcast', (expression,), expression.shape[:-1], direction='decode', storage_dtype=dtype,
                bit_order='least_significant_first', dtype=dtype)


@beartype
def IsFinite(value: object) -> Expression:
    # Construct a predicate excluding nonfinite patterns in the specified representation.
    expression = constant(value)
    if expression.sort != 'Real':
        raise TypeError('IsFinite requires numeric values.')
    return node('isfinite', (expression,), expression.shape, sort='Bool')
