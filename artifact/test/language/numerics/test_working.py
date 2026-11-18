from fractions import Fraction
import unittest

import neuralsat as ns


class WorkingTests(unittest.TestCase):
    # Group regression checks for working behavior.
    def test_enclosing_constants_never_rewrites_original_specification(self):
        # Check enclosing constants never rewrites original specification.
        x = ns.Expression('symbol', value='x')
        lower = ns.Literal('0.10000000000000000000000000000000001')
        upper = ns.Literal('0.10000000000000000000000000000000002')
        spec = ns.Specification(x >= lower, x <= upper)
        before = spec.assertions
        for dtype in ('float32', 'float64'):
            working = spec.enclose_constants(dtype=dtype)
            self.assertIs(spec.assertions, before)
            self.assertEqual(working[0].original.literal.text, lower.text)
            self.assertIs(working[0].original, spec.assertions[0].operands[1])
            self.assertFalse(spec.evaluate({'x': Fraction(working[0].interval.lower)}))
            self.assertTrue(spec.evaluate({'x': (lower.value + upper.value) / 2}))

    def test_shared_constants_and_empty_specification(self):
        # Check shared constants and empty specification.
        x = ns.Expression('symbol', value='x')
        bound = (x >= ns.Literal('0.1')).operands[1]
        spec = ns.Specification(x >= bound, x <= bound)
        self.assertEqual(len(spec.enclose_constants()), 1)
        self.assertEqual(ns.Specification().enclose_constants(), ())
        with self.assertRaises(ValueError):
            ns.Specification().enclose_constants(dtype='float16')


if __name__ == '__main__':
    unittest.main()
