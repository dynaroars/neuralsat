from fractions import Fraction
from beartype.roar import BeartypeCallHintParamViolation
import unittest

from neuralsat.language.core.evaluation import evaluate
from neuralsat.language.core.expression import And, Expression, Not, Or


class ExpressionTests(unittest.TestCase):
    # Group regression checks for expression behavior.
    def test_affine_expression_and_equality(self):
        # Check affine expression and equality.
        x = Expression('symbol', value='x')
        condition = (2 * x + Fraction(1, 3)) == 1
        self.assertTrue(evaluate(condition, {'x': Fraction(1, 3)}))
        self.assertFalse(evaluate(condition, {'x': 0}))

    def test_connectives(self):
        # Check connectives.
        x = Expression('symbol', value='x')
        condition = And(x >= 0, Or(x < 1, x > 2), Not(x == 3))
        self.assertTrue(evaluate(condition, {'x': 0}))
        self.assertFalse(evaluate(condition, {'x': 1}))
        self.assertFalse(evaluate(condition, {'x': 3}))

    def test_complete_concrete_assignment_required(self):
        # Check complete concrete assignment required.
        x = Expression('symbol', value='x')
        for value in (True, x, '1'):
            with self.subTest(value=type(value)), self.assertRaises(TypeError):
                evaluate(x >= 0, {'x': value})

    def test_nonfinite_values_are_rejected(self):
        # Check nonfinite values are rejected.
        x = Expression('symbol', value='x')
        for value in (float('nan'), float('inf'), -float('inf')):
            with self.subTest(value=value), self.assertRaises((ValueError, OverflowError)):
                x <= value

    def test_malformed_nodes_are_rejected(self):
        # Check malformed nodes are rejected.
        with self.assertRaises(BeartypeCallHintParamViolation):
            Expression('constant', value=1)
        with self.assertRaises(ValueError):
            Expression('not', (), sort='Bool')
        with self.assertRaises(TypeError):
            Expression('and', (Expression('symbol', value='x'),), sort='Bool')


if __name__ == '__main__':
    unittest.main()
