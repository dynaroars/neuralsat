from dataclasses import dataclass
from fractions import Fraction
import math
import struct

from ..expression import constant
from ..precision import enclose


@dataclass(frozen=True, slots=True)
class RoundedInterval:
    lower: float
    upper: float
    dtype: str
    direction: str

    @property
    def empty(self) -> bool:
        return self.lower > self.upper


def round_interval(lower: object, upper: object, *, dtype: str = 'float32',
                   direction: str, lower_closed: bool = True, upper_closed: bool = True) -> RoundedInterval:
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


def __exact(value: object) -> Fraction:
    expression = constant(value)
    if expression.operator != 'constant' or expression.sort != 'Real' or expression.shape:
        raise TypeError('Interval rounding requires exact scalar numeric constants.')
    return expression.value


def __next(value: float, direction: int, dtype: str) -> float:
    if dtype == 'float64':
        return math.nextafter(value, math.inf if direction > 0 else -math.inf)
    if value == 0:
        tiny = struct.unpack('!f', struct.pack('!I', 1))[0]
        return tiny if direction > 0 else -tiny
    bits = struct.unpack('!I', struct.pack('!f', value))[0]
    bits += direction if value > 0 else -direction
    return struct.unpack('!f', struct.pack('!I', bits))[0]
