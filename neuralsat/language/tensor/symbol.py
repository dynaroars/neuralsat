from beartype import beartype
from ..core.expression import Expression
from .shape import validate_shape


DTYPES = frozenset({'real', 'bool', 'float16', 'bfloat16', 'float32', 'float64',
                    'int8', 'uint8', 'int16', 'int32', 'int64'})


@beartype
def Tensor(name: str, *, shape: tuple[int, ...], dtype: str = 'real') -> Expression:
    # Declare a named symbolic tensor with a validated shape and dtype.
    validate_shape(shape)
    if dtype not in DTYPES:
        raise ValueError(f'Unsupported symbolic tensor dtype: {dtype}')
    return Expression('symbol', value=name, shape=shape, sort='Bool' if dtype == 'bool' else 'Real',
                      attributes=(('dtype', dtype),))
