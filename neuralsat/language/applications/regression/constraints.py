from ...domains.box import Box, In
from ...expression import Expression, Not, constant
from ...nonlinear.functions import Abs
from ...tensor.reductions import Any, Sum


def Within(output: object, lower: object, upper: object) -> Expression:
    return In(output, Box(lower, upper))


def Outside(output: object, lower: object, upper: object) -> Expression:
    return Not(Within(output, lower, upper))


def ErrorExceeds(output: object, reference: object, tolerance: object, *, norm: str = 'linf') -> Expression:
    tolerance = constant(tolerance)
    if tolerance.operator != 'constant' or tolerance.sort != 'Real' or tolerance.value < 0:
        raise ValueError('Error tolerance must be a concrete nonnegative scalar.')
    difference = constant(output) - reference
    if norm == 'linf':
        return Any(Abs(difference) > tolerance)
    if norm == 'l1':
        return Sum(Abs(difference)) > tolerance
    if norm == 'l2':
        return Sum(difference**2) > tolerance**2
    raise ValueError('Supported error norms are linf, l1, and l2.')
