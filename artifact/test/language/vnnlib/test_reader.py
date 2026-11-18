from fractions import Fraction
from pathlib import Path
import unittest

import vnnlib
from neuralsat.language.core.evaluation import evaluate
from neuralsat.language.vnnlib.reader import read_vnnlib


HEADER = '''(vnnlib-version <2.0>)
(declare-network N (declare-input X float32 [2]) (declare-output Y float32 [2]))
'''
FIXTURES = Path(__file__).resolve().parents[3] / 'fixtures/vnnlib'


class VnnlibTests(unittest.TestCase):
    # Group regression checks for vnnlib behavior.
    def test_exact_literal_text_survives_official_float_rounding(self):
        # Check exact literal text survives official float rounding.
        text = (FIXTURES / 'precision.vnnlib').read_text()
        official = vnnlib.parse_query_string(text)
        document = read_vnnlib(text)
        for original, assertion in zip(official.assertions, document.assertions):
            literal = assertion.operands[1]
            self.assertEqual(literal.literal.text, original.expr.rhs.lexeme)
            self.assertEqual(literal.value, Fraction(original.expr.rhs.lexeme))
            self.assertNotEqual(literal.value, Fraction(original.expr.rhs.value))
        self.assertNotEqual(document.assertions[0].operands[1].value,
                            document.assertions[1].operands[1].value)
        self.assertEqual(official.assertions[0].expr.rhs.value, official.assertions[1].expr.rhs.value)

    def test_declarations_preserve_types_shapes_and_unreferenced_ports(self):
        # Check declarations preserve types shapes and unreferenced ports.
        document = read_vnnlib(HEADER + '(assert (< Y[0] 0.0))')
        self.assertEqual(document.declarations[0].inputs[0].shape, (2,))
        self.assertEqual(document.declarations[0].inputs[0].dtype, 'F32')
        self.assertEqual(document.declarations[0].outputs[0].kind, 'Output')
        self.assertEqual(list(document.symbols), ['N.Y[0]'])

    def test_real_declarations_are_distinct_from_float32(self):
        # Check real declarations are distinct from float32.
        document = read_vnnlib(HEADER.replace('float32', 'real') + '(assert (< X[0] 0.1))')
        self.assertEqual(document.declarations[0].inputs[0].dtype, 'Real')

    def test_literal_longer_than_float64_precision_stays_exact(self):
        # Check literal longer than float64 precision stays exact.
        text = '0.' + '1234567890' * 20
        document = read_vnnlib(HEADER + f'(assert (< X[0] {text}))')
        literal = document.assertions[0].operands[1]
        self.assertEqual(literal.value, Fraction(text))
        self.assertEqual(literal.literal.text, text)

    def test_disjuncts_keep_input_output_relationships(self):
        # Check disjuncts keep input output relationships.
        document = read_vnnlib(HEADER + '''
            (assert (or (and (== X[0] 0.0) (== Y[0] 1.0))
                        (and (== X[0] 1.0) (== Y[0] 0.0))))''')
        formula = document.assertions[0]
        self.assertTrue(evaluate(formula, {'N.X[0]': 0, 'N.Y[0]': 1}))
        self.assertTrue(evaluate(formula, {'N.X[0]': 1, 'N.Y[0]': 0}))
        self.assertFalse(evaluate(formula, {'N.X[0]': 0, 'N.Y[0]': 0}))
        self.assertFalse(evaluate(formula, {'N.X[0]': 1, 'N.Y[0]': 1}))

    def test_undeclared_and_out_of_range_variables_are_rejected(self):
        # Check undeclared and out of range variables are rejected.
        for expression in ('(>= X[2] 0.0)', '(>= Z[0] 0.0)', '(>= X[0,0] 0.0)'):
            with self.subTest(expression=expression), self.assertRaises(ValueError):
                read_vnnlib(HEADER + f'(assert {expression})')

    def test_unsupported_hidden_and_integer_ports(self):
        # Check unsupported hidden and integer ports.
        hidden = HEADER.replace('(declare-output', '(declare-hidden H float32 [2] "hidden") (declare-output')
        with self.assertRaisesRegex(NotImplementedError, 'Hidden'):
            read_vnnlib(hidden + '(assert (>= H[0] 0.0))')
        with self.assertRaisesRegex(NotImplementedError, 'tensor type'):
            read_vnnlib(HEADER.replace('float32', 'int32') + '(assert (>= X[0] 0))')

    def test_legacy_format_is_not_silently_rewritten(self):
        # Check legacy format is not silently rewritten.
        with self.assertRaisesRegex(ValueError, 'Official VNNLIB parser'):
            read_vnnlib('(declare-const X_0 Real)(assert (>= X_0 0))')

    def test_large_or_stays_one_expression(self):
        # Check large or stays one expression.
        clauses = ' '.join(f'(>= Y[0] {index}.0)' for index in range(10000))
        document = read_vnnlib(HEADER + f'(assert (or {clauses}))')
        self.assertEqual(len(document.assertions), 1)
        self.assertEqual(len(document.assertions[0].operands), 10000)
        self.assertFalse(evaluate(document.assertions[0], {'N.Y[0]': -1}))


if __name__ == '__main__':
    unittest.main()
