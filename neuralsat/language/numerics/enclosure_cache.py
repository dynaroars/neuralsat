from collections import OrderedDict
from fractions import Fraction
from beartype import beartype
from .precision import FloatEnclosure, enclose


@beartype
class EnclosureCache:
    # Bound exact rational rounding results within the lifetime of their compilation.
    def __init__(self, capacity: int):
        # Keep immutable scalar enclosures without retaining tensors or execution devices.
        if capacity < 0:
            raise ValueError('Cache capacity must be nonnegative.')
        self.capacity = capacity
        self.entries = OrderedDict()

    def enclose(self, value: Fraction, *, dtype: str) -> FloatEnclosure:
        # Reuse the same adjacent floating endpoints for an identical exact value and target format.
        key = value, dtype
        result = self.entries.get(key)
        if result is not None:
            self.entries.move_to_end(key)
            return result
        result = enclose(value, dtype=dtype)
        self.entries[key] = result
        while len(self.entries) > self.capacity:
            self.entries.popitem(last=False)
        return result
