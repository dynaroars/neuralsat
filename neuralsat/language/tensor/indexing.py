from beartype import beartype
from ..core.expression import Expression
from .node import node


@beartype
def index_expression(value: Expression, index: object) -> Expression:
    # Validate tensor indices and construct the resulting symbolic selection.
    indices = index if isinstance(index, tuple) else (index,)
    if sum(item is Ellipsis for item in indices) > 1:
        raise IndexError('At most one ellipsis is allowed.')
    consumed = sum(item is not None and item is not Ellipsis for item in indices)
    if consumed > len(value.shape):
        raise IndexError('Too many indices for symbolic tensor.')
    expanded = []
    for item in indices:
        expanded.extend([slice(None)] * (len(value.shape) - consumed) if item is Ellipsis else [item])
    if not any(item is Ellipsis for item in indices):
        expanded.extend([slice(None)] * (len(value.shape) - consumed))
    shape, encoded, symbolic = [], [], []
    axis = 0
    for item in expanded:
        if item is None:
            shape.append(1)
            encoded.append(('newaxis',))
            continue
        size = value.shape[axis]
        axis += 1
        if type(item) is int:
            if not -size <= item < size:
                raise IndexError(f'Index {item} is outside dimension {size}.')
            encoded.append(('integer', item % size))
        elif isinstance(item, slice):
            start, stop, step = item.indices(size)
            shape.append(len(range(start, stop, step)))
            encoded.append(('slice', start, stop, step))
        elif isinstance(item, Expression):
            if item.shape or item.sort != 'Real' or dict(item.attributes).get('dtype') not in ('int64', 'int32'):
                raise TypeError('Symbolic indices must be scalar integer expressions, such as ArgMax.')
            symbolic.append(item)
            encoded.append(('symbolic', len(symbolic)))
        else:
            raise TypeError('Index with integers, slices, ellipsis, or scalar symbolic integers.')
    return node('index', (value, *symbolic), tuple(shape), sort=value.sort, indices=tuple(encoded),
                bounds='require_valid_index',
                dtype=dict(value.attributes).get('dtype', dict(value.attributes).get('source_dtype', 'real')))
