from itertools import product
from beartype import beartype
from ...language.core.expression import Expression, And, Or
from ...language.tensor.data import constant_elements


@beartype
def element(expression, index):
    # Select a Boolean tensor element while preserving its logical structure and broadcast semantics.
    if not expression.shape:
        return expression
    if expression.operator in ('and', 'or', 'not', '<', '<=', '>', '>=', '='):
        operands = tuple(select(value, index[-len(value.shape):] if value.shape else ()) for value in expression.operands)
        return Expression(expression.operator, operands, sort='Bool')
    if expression.operator in ('all', 'any'):
        value = expression.operands[0]
        attributes = dict(expression.attributes)
        axes = attributes['axis']
        fixed = iter(index)
        choices = []
        for axis, size in enumerate(value.shape):
            if axis in axes:
                choices.append(range(size))
                if attributes['keepdims']:
                    next(fixed)
            else:
                choices.append((next(fixed),))
        operands = tuple(element(value, item) for item in product(*choices))
        return {'all': And, 'any': Or}[expression.operator](*operands)
    raise NotImplementedError(f'No Boolean element selection for {expression.operator}.')


@beartype
def select(expression, index):
    # Select broadcast numeric operands or recursively select Boolean operands without losing exact constants.
    index = tuple(0 if size == 1 else value for size, value in zip(expression.shape, index, strict=True))
    if expression.sort == 'Bool':
        return element(expression, index)
    if not index:
        return expression
    if expression.operator == 'tensor_constant':
        position = 0
        for value, size in zip(index, expression.shape, strict=True):
            position = position*size+value
        return tuple(constant_elements(expression))[position]
    return expression[index]
