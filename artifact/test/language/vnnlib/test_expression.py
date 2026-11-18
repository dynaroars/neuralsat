from fractions import Fraction
import unittest

from neuralsat.language.core.evaluation import evaluate
from neuralsat.language.vnnlib.reader import read_vnnlib
from neuralsat.language.vnnlib.expression import adapt_expression
from artifact.test.language.vnnlib.test_reader import HEADER


class VnnlibExpressionTests(unittest.TestCase):
    # Group regression checks for vnnlib expression behavior.
    def test_arithmetic_and_nary_subtraction(self):
        # Check arithmetic and nary subtraction.
        document = read_vnnlib(HEADER + '(assert (== (- (+ (* 2.0 X[0]) 0.1) 0.2 0.3) 0.0))')
        self.assertTrue(evaluate(document.assertions[0], {'N.X[0]': Fraction(1, 5)}))
        self.assertFalse(evaluate(document.assertions[0], {'N.X[0]': 0}))

    def test_disequality_strictness_and_negation(self):
        # Check disequality strictness and negation.
        for operator, expected in (('!=', False), ('<', False), ('<=', True), ('>', False), ('>=', True)):
            document = read_vnnlib(HEADER + f'(assert ({operator} (- X[0]) -0.5))')
            self.assertEqual(evaluate(document.assertions[0], {'N.X[0]': Fraction(1, 2)}), expected)

    def test_unknown_ast_node_is_rejected(self):
        # Check unknown ast node is rejected.
        with self.assertRaisesRegex(NotImplementedError, 'Unsupported official'):
            adapt_expression(object(), {}, {})


if __name__ == '__main__':
    unittest.main()
