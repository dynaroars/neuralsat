from beartype import beartype
from ..core.expression import Expression, constant
from .node import node
from .data import constant_elements
from .shape import broadcast, normalize_axis, reshape_shape


@beartype
def Concat(*values: object, axis: int = 0) -> Expression:
    # Construct a symbolic concatenation along the selected tensor axis.
    operands = tuple(constant(value) for value in values)
    if not operands:
        raise ValueError('Concat requires at least one tensor.')
    index = normalize_axis(axis, len(operands[0].shape))
    shape = list(operands[0].shape)
    for value in operands:
        if value.sort != operands[0].sort or len(value.shape) != len(shape):
            raise ValueError('Concatenated tensors must have matching ranks and sorts.')
        if any(a != b for i, (a, b) in enumerate(zip(shape, value.shape)) if i != index):
            raise ValueError('Concatenated shapes must agree outside the concatenation axis.')
    shape[index] = sum(value.shape[index] for value in operands)
    return node('concat', operands, tuple(shape), sort=operands[0].sort, axis=index)


@beartype
def Stack(*values: object, axis: int = 0) -> Expression:
    # Insert an axis and concatenate symbolic operands along it.
    operands = tuple(constant(value) for value in values)
    if not operands:
        raise ValueError('Stack requires at least one value.')
    first = operands[0]
    if any(value.shape != first.shape or value.sort != first.sort for value in operands):
        raise ValueError('Stack requires equal shapes and sorts.')
    index = normalize_axis(axis, len(first.shape) + 1)
    shape = first.shape[:index] + (len(operands),) + first.shape[index:]
    return node('stack', operands, shape, sort=first.sort, axis=index)


@beartype
def Reshape(value: object, shape: tuple[int, ...]) -> Expression:
    # Construct a reshape after validating that the element count is preserved.
    expression = constant(value)
    return node('reshape', (expression,), reshape_shape(expression.shape, tuple(shape)), sort=expression.sort,
                dtype=dict(expression.attributes).get('dtype', dict(expression.attributes).get('source_dtype', 'real')))


@beartype
def Where(condition: object, yes: object, no: object) -> Expression:
    # Construct an elementwise conditional selection with compatible operand shapes.
    condition, yes, no = constant(condition), constant(yes), constant(no)
    if condition.sort != 'Bool' or yes.sort != no.sort:
        raise TypeError('Where requires a Boolean condition and matching branch sorts.')
    return node('where', (condition, yes, no), broadcast(condition.shape, yes.shape, no.shape), sort=yes.sort)


@beartype
def MatMul(left: object, right: object) -> Expression:
    # Construct a symbolic matrix product with compatible broadcast dimensions.
    left, right = constant(left), constant(right)
    if left.sort != 'Real' or right.sort != 'Real' or not left.shape or not right.shape:
        raise ValueError('MatMul requires numeric tensors with rank at least one.')
    a = (1, *left.shape) if len(left.shape) == 1 else left.shape
    b = (*right.shape, 1) if len(right.shape) == 1 else right.shape
    if a[-1] != b[-2]:
        raise ValueError('MatMul inner dimensions must agree.')
    shape = broadcast(a[:-2], b[:-2]) + (() if len(left.shape) == 1 else (a[-2],))
    shape += () if len(right.shape) == 1 else (b[-1],)
    return node('matmul', (left, right), shape)


@beartype
def Gather(value: object, indices: object, *, axis: int = -1) -> Expression:
    # Construct a symbolic gather with validated axis and index shapes.
    value, indices = constant(value), constant(indices)
    index = normalize_axis(axis, len(value.shape))
    dtype = dict(indices.attributes).get('dtype', dict(indices.attributes).get('source_dtype'))
    if indices.sort != 'Real':
        raise TypeError('Gather requires numeric integer indices.')
    if dtype not in ('int32', 'int64'):
        if indices.operator != 'tensor_constant' or any(item.value.denominator != 1 for item in constant_elements(indices)):
            raise TypeError('Gather requires integer indices.')
    if len(indices.shape) != len(value.shape):
        raise ValueError('Gather indices must have the same rank as the source.')
    outer = broadcast(value.shape[:index] + value.shape[index + 1:],
                      indices.shape[:index] + indices.shape[index + 1:])
    shape = outer[:index] + (indices.shape[index],) + outer[index:]
    return node('gather', (value, indices), shape, sort=value.sort, axis=index, bounds='require_valid_index')
