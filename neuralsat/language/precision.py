from dataclasses import dataclass
from fractions import Fraction
import math
import struct


@dataclass(frozen=True, slots=True)
class FloatEnclosure:
    lower: float
    upper: float
    dtype: str


def enclose(value: Fraction, *, dtype: str = 'float32') -> FloatEnclosure:
    if dtype not in ('float32', 'float64'):
        raise ValueError('Enclosures currently support float32 and float64.')
    if not isinstance(value, Fraction):
        raise TypeError('Enclose an exact Fraction, not an already-rounded float.')
    if value < 0:
        positive = enclose(-value, dtype=dtype)
        return FloatEnclosure(-positive.upper, -positive.lower, dtype)
    candidate = __nearest(value, dtype)
    if math.isinf(candidate):
        return FloatEnclosure(__neighbor(candidate, -1, dtype), candidate, dtype)
    represented = Fraction(candidate)
    if represented == value:
        return FloatEnclosure(candidate, candidate, dtype)
    if represented < value:
        return FloatEnclosure(candidate, __neighbor(candidate, 1, dtype), dtype)
    return FloatEnclosure(__neighbor(candidate, -1, dtype), candidate, dtype)


def __nearest(value: Fraction, dtype: str) -> float:
    try:
        candidate = float(value)
        if dtype == 'float32':
            candidate = struct.unpack('!f', struct.pack('!f', candidate))[0]
        return candidate
    except OverflowError:
        return math.inf


def __neighbor(value: float, direction: int, dtype: str) -> float:
    if dtype == 'float64':
        return math.nextafter(value, math.inf if direction > 0 else -math.inf)
    bits = struct.unpack('!I', struct.pack('!f', value))[0]
    return struct.unpack('!f', struct.pack('!I', bits + direction))[0]
