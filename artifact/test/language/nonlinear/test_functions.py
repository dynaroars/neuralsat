from fractions import Fraction
import math
import unittest

import neuralsat as ns
from neuralsat.language.core.evaluation import evaluate


class FunctionTests(unittest.TestCase):
    # Group regression checks for function behavior.
    def test_integer_powers_are_exact(self):
        # Check integer powers are exact.
        x = ns.Expression('symbol', value='x')
        self.assertEqual(evaluate(x**3, {'x': -2}), -8)
        self.assertEqual(evaluate(x**-2, {'x': 3}), Fraction(1, 9))
        self.assertEqual(evaluate(2**x, {'x': -3}), Fraction(1, 8))
        self.assertEqual(evaluate(ns.Pow(x, 0), {'x': 0}), 1)

    def test_reverse_division_and_absolute_value(self):
        # Check reverse division and absolute value.
        x = ns.Expression('symbol', value='x')
        self.assertEqual(evaluate(1 / x, {'x': 3}), Fraction(1, 3))
        self.assertEqual(evaluate(abs(x), {'x': -3}), 3)
        self.assertEqual(evaluate(ns.Abs(x), {'x': -3}), 3)

    def test_min_max_and_exact_square_root(self):
        # Check min max and exact square root.
        x = ns.Expression('symbol', value='x')
        self.assertEqual(evaluate(ns.Max(0, ns.Min(x, 1)), {'x': 2}), 1)
        self.assertEqual(evaluate(ns.Sqrt(x), {'x': Fraction(4, 9)}), Fraction(2, 3))

    def test_transcendentals_require_explicit_approximation(self):
        # Check transcendentals require explicit approximation.
        for expression in (ns.Exp(1), ns.Log(2), ns.Sqrt(2), ns.Pow(2, Fraction(1, 2))):
            with self.subTest(operator=expression.operator), self.assertRaisesRegex(ValueError, 'approximate=True'):
                evaluate(expression, {})
        self.assertAlmostEqual(evaluate(ns.Exp(1), {}, approximate=True), math.e)
        self.assertAlmostEqual(evaluate(ns.Log(2), {}, approximate=True), math.log(2))
        self.assertAlmostEqual(evaluate(ns.Sqrt(2), {}, approximate=True), math.sqrt(2))
        self.assertAlmostEqual(evaluate(ns.Pow(2, Fraction(1, 2)), {}, approximate=True), math.sqrt(2))

    def test_composed_nonlinear_specification(self):
        # Check composed nonlinear specification.
        x = ns.Expression('symbol', value='x')
        spec = ns.Specification(ns.Exp(-(x**2)) >= Fraction(1, 2))
        self.assertTrue(spec.evaluate({'x': 0}, approximate=True))
        self.assertFalse(spec.evaluate({'x': 1}, approximate=True))

    def test_invalid_domains_and_overflow(self):
        # Check invalid domains and overflow.
        for expression in (ns.Log(0), ns.Log(-1), ns.Sqrt(-1)):
            with self.subTest(operator=expression.operator), self.assertRaises(ValueError):
                evaluate(expression, {}, approximate=True)
        with self.assertRaises(ZeroDivisionError):
            evaluate(ns.Pow(0, -1), {})
        with self.assertRaises(NotImplementedError):
            evaluate(ns.Pow(-8, Fraction(1, 3)), {}, approximate=True)
        with self.assertRaises(OverflowError):
            evaluate(ns.Exp(1000), {}, approximate=True)
        with self.assertRaises(OverflowError):
            evaluate(ns.Exp(700) * ns.Exp(700), {}, approximate=True)

    def test_boolean_operands_and_bad_arities_are_rejected(self):
        # Check boolean operands and bad arities are rejected.
        for function in (ns.Exp, ns.Log, ns.Sqrt, ns.Abs):
            with self.subTest(function=function.__name__), self.assertRaises(TypeError):
                function(True)
        with self.assertRaises(ValueError):
            ns.Min()
        with self.assertRaises(ValueError):
            ns.Max(1)
        with self.assertRaises(TypeError):
            ns.Pow(2, True)


if __name__ == '__main__':
    unittest.main()
