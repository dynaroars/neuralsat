from beartype import beartype
from ..core.expression import Expression, constant
from .node import node
from .shape import normalize_axis, reduction_axes, reduction_shape


@beartype
def All(value: object, *, axis: int | tuple[int, ...] | None = None, keepdims: bool = False) -> Expression:
    # Require every Boolean element along the selected axes to hold.
    return __reduce('all', value, axis, keepdims, 'Bool', 'Bool')


@beartype
def Any(value: object, *, axis: int | tuple[int, ...] | None = None, keepdims: bool = False) -> Expression:
    # Require at least one Boolean element along the selected axes to hold.
    return __reduce('any', value, axis, keepdims, 'Bool', 'Bool')


@beartype
def Count(value: object, *, axis: int | tuple[int, ...] | None = None, keepdims: bool = False) -> Expression:
    # Count true Boolean elements along the requested axes.
    return __reduce('count', value, axis, keepdims, 'Bool', 'Real')


@beartype
def Sum(value: object, *, axis: int | tuple[int, ...] | None = None, keepdims: bool = False) -> Expression:
    # Construct a numeric reduction over explicitly selected tensor axes.
    return __reduce('sum', value, axis, keepdims, 'Real', 'Real')


@beartype
def ArgMax(value: object, *, axis: int = -1, tie_break: str = 'first', keepdims: bool = False) -> Expression:
    # Construct a symbolic maximizing index with explicit tie handling.
    expression = constant(value)
    index = normalize_axis(axis, len(expression.shape))
    if expression.sort != 'Real' or expression.shape[index] == 0:
        raise ValueError('ArgMax requires a nonempty numeric axis.')
    if tie_break not in ('first', 'last'):
        raise ValueError('ArgMax tie_break must be first or last.')
    return node('argmax', (expression,), reduction_shape(expression.shape, index, keepdims),
                axis=index, keepdims=keepdims, tie_break=tie_break, dtype='int64')


@beartype
def __reduce(operator: str, value: object, axis: int | tuple[int, ...] | None, keepdims: bool,
             input_sort: str, output_sort: str) -> Expression:
    # Construct a typed reduction with normalized axes and the corresponding result shape.
    expression = constant(value)
    if expression.sort != input_sort:
        raise TypeError(f'{operator} requires {input_sort} values.')
    index = reduction_axes(axis, len(expression.shape))
    return node(operator, (expression,), reduction_shape(expression.shape, index, keepdims),
                sort=output_sort, axis=index, keepdims=keepdims,
                dtype='int64' if operator == 'count' else 'real')
