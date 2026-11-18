from beartype import beartype
from dataclasses import dataclass
from fractions import Fraction
import math
import struct

from ..core.expression import constant
from ..numerics.precision import enclose


@beartype
@dataclass(frozen=True, slots=True)
class RoundedInterval:
    # Store representable interval endpoints separately from their exact specification.
    lower: float
    upper: float
    dtype: str
    direction: str

    @property
    def empty(self) -> bool:
        # Check whether the rounded endpoints leave any admissible value.
        return self.lower > self.upper


@beartype
def round_interval(lower: object, upper: object, *, dtype: str = 'float32',
                   direction: str, lower_closed: bool = True, upper_closed: bool = True) -> RoundedInterval:
    # Round exact interval endpoints inward or outward while preserving strict-boundary semantics.
    if dtype not in ('float32', 'float64'):
        raise ValueError('Interval rounding supports float32 and float64.')
    lower, upper = __exact(lower), __exact(upper)
    if direction not in ('outward', 'inward'):
        raise ValueError('Choose outward or inward interval rounding explicitly.')
    if lower > upper or (lower == upper and not (lower_closed and upper_closed)):
        return RoundedInterval(math.inf, -math.inf, dtype, direction)
    left, right = enclose(lower, dtype=dtype), enclose(upper, dtype=dtype)
    if direction == 'outward':
        return RoundedInterval(left.lower, right.upper, dtype, direction)
    low, high = left.upper, right.lower
    if not lower_closed and math.isfinite(low) and Fraction(low) == lower:
        low = __next(low, 1, dtype)
    if not upper_closed and math.isfinite(high) and Fraction(high) == upper:
        high = __next(high, -1, dtype)
    if low == math.inf or high == -math.inf:
        return RoundedInterval(math.inf, -math.inf, dtype, direction)
    return RoundedInterval(low, high, dtype, direction)


@beartype
def __exact(value: object) -> Fraction:
    # Convert an interval endpoint to its exact rational representation.
    expression = constant(value)
    if expression.operator != 'constant' or expression.sort != 'Real' or expression.shape:
        raise TypeError('Interval rounding requires exact scalar numeric constants.')
    return expression.value


@beartype
def __next(value: float, direction: int, dtype: str) -> float:
    # Move an interval endpoint to the next representable value in the chosen direction.
    if dtype == 'float64':
        return math.nextafter(value, math.inf if direction > 0 else -math.inf)
    if value == 0:
        tiny = struct.unpack('!f', struct.pack('!I', 1))[0]
        return tiny if direction > 0 else -tiny
    bits = struct.unpack('!I', struct.pack('!f', value))[0]
    bits += direction if value > 0 else -direction
    return struct.unpack('!f', struct.pack('!I', bits))[0]
