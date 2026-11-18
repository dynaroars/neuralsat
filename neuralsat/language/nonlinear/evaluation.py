from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from beartype import beartype
import math


@beartype
@dataclass(frozen=True)
class Transcendental:
    # Evaluate a scalar transcendental function only under the permitted approximation policy.
    function: Callable

    def __call__(self, values, *, approximate):
        # Require explicit approximation before evaluating the scalar transcendental function.
        if not approximate:
            raise ValueError(f'{self.function.__name__} requires approximate=True for numerical evaluation.')
        return self.function(values[0])


@beartype
def sqrt(values, *, approximate):
    # Evaluate a square root while enforcing the domain and approximation policy.
    value = values[0]
    if value < 0:
        raise ValueError('Sqrt requires a nonnegative real value.')
    if isinstance(value, Fraction):
        numerator, denominator = math.isqrt(value.numerator), math.isqrt(value.denominator)
        if numerator**2 == value.numerator and denominator**2 == value.denominator:
            return Fraction(numerator, denominator)
    return Transcendental(math.sqrt)(values, approximate=approximate)


@beartype
def log(values, *, approximate):
    # Evaluate a logarithm while enforcing its scalar domain and approximation policy.
    if values[0] <= 0:
        raise ValueError('Log requires a positive real value.')
    return Transcendental(math.log)(values, approximate=approximate)


@beartype
def power(values, *, approximate):
    # Preserve exact integer powers and require explicit approximation for other exponents.
    base, exponent = values
    if exponent == int(exponent):
        return base**int(exponent)
    if base == 0 and exponent < 0:
        raise ZeroDivisionError('Zero cannot be raised to a negative power.')
    if base < 0:
        raise NotImplementedError('Noninteger powers of negative bases are not supported in real evaluation.')
    if not approximate:
        raise ValueError('Noninteger powers require approximate=True for numerical evaluation.')
    return math.pow(base, exponent)
