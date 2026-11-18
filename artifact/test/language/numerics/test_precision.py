from fractions import Fraction
from beartype.roar import BeartypeCallHintParamViolation
import math
import random
import struct
import unittest

from neuralsat.language.numerics.precision import enclose


def reference_positive_bounds(value: Fraction, dtype: str) -> tuple[float, float]:
    # Find enclosing floating-point bit patterns independently of the production rounding code.
    formats = ('!I', '!f', 0x7f7fffff) if dtype == 'float32' else ('!Q', '!d', 0x7fefffffffffffff)
    integer, floating, maximum = formats
    lower_bits, upper_bits = 0, maximum
    while lower_bits < upper_bits:
        middle = (lower_bits + upper_bits + 1) // 2
        candidate = struct.unpack(floating, struct.pack(integer, middle))[0]
        if Fraction(candidate) <= value:
            lower_bits = middle
        else:
            upper_bits = middle - 1
    lower = struct.unpack(floating, struct.pack(integer, lower_bits))[0]
    if Fraction(lower) == value:
        return lower, lower
    upper = struct.unpack(floating, struct.pack(integer, lower_bits + 1))[0]
    return lower, upper


class PrecisionTests(unittest.TestCase):
    # Group regression checks for precision behavior.
    def test_exact_values_are_not_widened(self):
        # Check exact values are not widened.
        for dtype in ('float32', 'float64'):
            for value in (Fraction(0), Fraction(1, 2), Fraction(-4), Fraction(1, 2**100)):
                bounds = enclose(value, dtype=dtype)
                self.assertEqual(Fraction(bounds.lower), value)
                self.assertEqual(bounds.lower, bounds.upper)

    def test_inexact_boundaries_and_double_rounding(self):
        # Check inexact boundaries and double rounding.
        values = [Fraction('0.1'), Fraction('-0.1'), Fraction(1) + Fraction(1, 2**24) + Fraction(1, 2**100),
                  Fraction(1) + Fraction(1, 2**53) - Fraction(1, 2**200)]
        for dtype in ('float32', 'float64'):
            for value in values:
                with self.subTest(dtype=dtype, value=value):
                    bounds = enclose(value, dtype=dtype)
                    self.assertLessEqual(Fraction(bounds.lower), value)
                    self.assertGreaterEqual(Fraction(bounds.upper), value)

    def test_extremes_and_random_values_against_bit_search(self):
        # Check extremes and random values against bit search.
        randomizer = random.Random(17)
        values = [Fraction('1e400'), Fraction('1e-400'), Fraction(1, 2**150), Fraction(1, 2**1075)]
        values.extend(Fraction(randomizer.randrange(1, 10**20), randomizer.randrange(1, 10**20))
                      * Fraction(2) ** randomizer.randrange(-1100, 1100) for _ in range(200))
        for dtype in ('float32', 'float64'):
            for value in values:
                lower, upper = reference_positive_bounds(value, dtype)
                bounds = enclose(value, dtype=dtype)
                self.assertEqual((bounds.lower, bounds.upper), (lower, upper))
                negative = enclose(-value, dtype=dtype)
                self.assertEqual((negative.lower, negative.upper), (-upper, -lower))

    def test_overflow_returns_explicit_infinite_endpoint(self):
        # Check overflow returns explicit infinite endpoint.
        bounds = enclose(Fraction('1e400'), dtype='float64')
        self.assertTrue(math.isfinite(bounds.lower))
        self.assertEqual(bounds.upper, math.inf)

    def test_invalid_dtype_and_already_rounded_input(self):
        # Check invalid dtype and already rounded input.
        with self.assertRaises(ValueError):
            enclose(Fraction(1), dtype='float16')
        with self.assertRaises(BeartypeCallHintParamViolation):
            enclose(0.1)


if __name__ == '__main__':
    unittest.main()
