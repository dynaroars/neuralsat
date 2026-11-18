from fractions import Fraction
import unittest
import torch
import neuralsat as ns
from neuralsat.compiler.verification.affine import Extractor
from neuralsat.language.core.expression import constant


class ArithmeticTests(unittest.TestCase):
    # Check exact arithmetic extraction and preserved nonlinear computations independently of core bounds.
    def test_signed_addition_and_cancellation(self):
        # Broadcast scalar subtraction and retain exact coefficients after cancellation.
        x, y = ns.Tensor('x', shape=(2,)), ns.Tensor('y', shape=())
        extractor = Extractor()
        form = extractor(2*x-y+ns.Literal('0.1'))
        self.assertEqual(form.shape, (2,))
        for index, cell in enumerate(form.cells):
            self.assertEqual(cell.terms, {(id(x), index): Fraction(2), (id(y), 0): Fraction(-1)})
            self.assertEqual(cell.offset, Fraction(1, 10))
        cancelled = extractor(x-x)
        self.assertTrue(all(not cell.terms and cell.offset == 0 for cell in cancelled.cells))
        self.assertIn(id(x), cancelled.dependencies)

    def test_symbolic_factor_on_either_side(self):
        # Preserve broadcast coordinate identities whether the constant factor appears first or last.
        x = ns.Tensor('x', shape=(2, 1))
        factors = torch.tensor([2, -3])
        shifted = x+ns.Literal('0.5')
        for expression in (shifted*factors, factors*shifted):
            form = Extractor()(expression)
            self.assertEqual(form.shape, (2, 2))
            for index, cell in enumerate(form.cells):
                self.assertEqual(cell.terms, {(id(x), index//2): Fraction((2, -3)[index % 2])})
                self.assertEqual(cell.offset, Fraction((2, -3)[index % 2], 2))

    def test_exact_constant_division(self):
        # Divide symbolic coefficients and constant offsets without floating-point rounding.
        x = ns.Tensor('x', shape=())
        cell = Extractor()((x+1)/ns.Literal('0.3')).cells[0]
        self.assertEqual(cell.terms, {(id(x), 0): Fraction(10, 3)})
        self.assertEqual(cell.offset, Fraction(10, 3))
        self.assertEqual(Extractor()(constant(3)/2).cells[0].offset, Fraction(3, 2))

    def test_nonlinear_and_zero_divisor_fallback(self):
        # Keep symbolic products and undefined or symbolic divisors as complete graph terms.
        x, y = ns.Tensor('x', shape=(2,)), ns.Tensor('y', shape=(2,))
        for expression in (x*y, x/y, x/torch.tensor([1, 0])):
            extractor = Extractor()
            form = extractor(expression)
            self.assertIs(extractor.atoms[id(expression)], expression)
            for index, cell in enumerate(form.cells):
                self.assertEqual(cell.terms, {(id(expression), index): Fraction(1)})
            self.assertIn(id(expression), form.dependencies)

    def test_zero_product_preserves_definedness(self):
        # Preserve an undefined divisor dependency even when its product cancels algebraically.
        x = ns.Tensor('x', shape=())
        reciprocal = 1/x
        form = Extractor()(0*reciprocal)
        self.assertEqual(form.cells[0].terms, {})
        self.assertEqual(form.cells[0].offset, 0)
        self.assertIn(id(reciprocal), form.dependencies)
