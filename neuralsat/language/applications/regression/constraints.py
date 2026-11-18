from beartype import beartype
from ...domains.box import Box, In
from ...core.expression import Expression, Not, constant
from ...nonlinear.functions import Abs
from ...tensor.reductions import Any, Sum


@beartype
def Within(output: object, lower: object, upper: object) -> Expression:
    # Constrain all output elements to the specified interval.
    return In(output, Box(lower, upper))


@beartype
def Outside(output: object, lower: object, upper: object) -> Expression:
    # Express a violation of at least one output-box limit.
    return Not(Within(output, lower, upper))


@beartype
def ErrorExceeds(output: object, reference: object, tolerance: object, *, norm: str = 'linf') -> Expression:
    # Express that the output error exceeds the supplied regression tolerance.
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
