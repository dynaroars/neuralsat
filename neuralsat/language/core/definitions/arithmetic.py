from fractions import Fraction
from math import prod
import operator
from ..schema import Operation, operations
from ..scalar import Apply, Reduce, Scalar
from ..validation import Arity, Elementwise


def subtract(values, *, approximate):
    # Evaluate unary negation or left-to-right scalar subtraction.
    return -values[0] if len(values) == 1 else values[0]-values[1]


def add(values):
    # Sum evaluated scalar operands without introducing a floating-point conversion.
    return sum(values, Fraction(0))


def multiply(values):
    # Multiply evaluated scalar operands without introducing a floating-point conversion.
    return prod(values, start=Fraction(1))


operations.register('+')(Operation('Real', Elementwise(Arity(2, None), 'Real', 'Real'), Scalar(Reduce(add))))
operations.register('*')(Operation('Real', Elementwise(Arity(2, None), 'Real', 'Real'), Scalar(Reduce(multiply))))
operations.register('-')(Operation('Real', Elementwise(Arity(1, 2), 'Real', 'Real'), Scalar(subtract)))
operations.register('/')(Operation('Real', Elementwise(Arity(2, 2), 'Real', 'Real'), Scalar(Apply(operator.truediv))))
