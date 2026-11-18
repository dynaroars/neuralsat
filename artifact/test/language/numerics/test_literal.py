from fractions import Fraction
from beartype.roar import BeartypeCallHintParamViolation
import unittest

import neuralsat as ns


class LiteralTests(unittest.TestCase):
    # Group regression checks for literal behavior.
    def test_decimal_is_not_converted_through_float(self):
        # Check decimal is not converted through float.
        text = '0.10000000000000000000000000000000000000001'
        literal = ns.Literal(text)
        self.assertEqual(literal.text, text)
        self.assertEqual(literal.value, Fraction(text))
        self.assertNotEqual(literal.value, Fraction(float(text)))

    def test_spelling_and_source_type_are_retained(self):
        # Check spelling and source type are retained.
        literal = ns.Literal('-0.0000', source_type='FloatConstant')
        self.assertEqual(literal.text, '-0.0000')
        self.assertEqual(literal.source_type, 'FloatConstant')
        self.assertEqual(literal.value, 0)

    def test_scientific_literals_and_invalid_values(self):
        # Check scientific literals and invalid values.
        self.assertEqual(ns.Literal('1e-400').value, Fraction(1, 10**400))
        for text in ('NaN', 'inf', '1/3', ' 0.1 '):
            with self.subTest(text=text), self.assertRaises(ValueError):
                ns.Literal(text)
        with self.assertRaises(BeartypeCallHintParamViolation):
            ns.Literal(0.1)

    def test_constant_metadata_cannot_disagree_with_value(self):
        # Check constant metadata cannot disagree with value.
        with self.assertRaisesRegex(ValueError, 'exactly'):
            ns.Expression('constant', value=Fraction(1, 10), literal=ns.Literal('0.2'))


if __name__ == '__main__':
    unittest.main()
