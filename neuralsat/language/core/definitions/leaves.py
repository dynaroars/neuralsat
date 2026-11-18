from fractions import Fraction
from beartype import beartype
from ..schema import Operation, operations


@beartype
def symbol(expression) -> None:
    # Validate a symbolic leaf's name, sort, and lack of operands.
    if not isinstance(expression.value, str) or not expression.value or expression.operands:
        raise ValueError('A symbol requires a nonempty name and no operands.')


@beartype
def constant(expression) -> None:
    # Validate the shape, sort, and value of a scalar constant leaf.
    expected = {'Bool': bool, 'Real': Fraction}[expression.sort]
    if type(expression.value) is not expected or expression.operands or expression.shape:
        raise TypeError(f'A {expression.sort} constant requires {expected.__name__}.')


@beartype
def constant_value(expression, operands, values, approximate):
    # Return the exact value carried by a scalar constant expression.
    return expression.value


@beartype
def symbol_value(expression, operands, values, approximate):
    # Retrieve a symbolic leaf's assigned scalar value.
    from ..expression import constant
    if expression.shape or dict(expression.attributes).get('dtype', 'real') != 'real':
        raise NotImplementedError('Symbol evaluation requires a tensor or typed evaluator.')
    value = constant(values[expression.value])
    if value.operator != 'constant' or value.sort != expression.sort:
        raise TypeError(f'Assignment for {expression.value} must be a concrete {expression.sort}.')
    return value.value


operations.register('symbol')(Operation('Real', symbol, symbol_value))
operations.register('constant')(Operation('Real', constant, constant_value))
