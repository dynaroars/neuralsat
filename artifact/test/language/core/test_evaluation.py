from fractions import Fraction
import unittest

from neuralsat.language.core.evaluation import evaluate
from neuralsat.language.core.expression import Expression


class EvaluationTests(unittest.TestCase):
    # Group regression checks for evaluation behavior.
    def test_shared_subexpression_is_evaluated_consistently(self):
        # Check shared subexpression is evaluated consistently.
        x = Expression('symbol', value='x')
        shared = 2 * x - Fraction(1, 3)
        self.assertEqual(evaluate(shared + shared, {'x': 1}), Fraction(10, 3))

    def test_python_float_retains_its_binary_value(self):
        # Check python float retains its binary value.
        x = Expression('symbol', value='x')
        self.assertEqual(evaluate(x, {'x': 0.1}), Fraction(0.1))
        self.assertNotEqual(evaluate(x, {'x': 0.1}), Fraction(1, 10))

    def test_zero_divisor_is_not_a_satisfying_value(self):
        # Check zero divisor is not a satisfying value.
        x = Expression('symbol', value='x')
        with self.assertRaises(ZeroDivisionError):
            evaluate(x / 0, {'x': 1})


if __name__ == '__main__':
    unittest.main()
