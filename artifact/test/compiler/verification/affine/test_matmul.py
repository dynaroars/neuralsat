from dataclasses import replace
from fractions import Fraction
import unittest
import torch
import neuralsat as ns
from neuralsat.common.budget import Budget
from neuralsat.compiler.verification.affine import Extractor
from neuralsat.compiler.verification.clauses import groups
from neuralsat.settings import DEFAULTS


class MatMulTests(unittest.TestCase):
    # Check exact contraction semantics and sharing of independently written affine predicates.
    def test_broadcast_products(self):
        # Match per-coordinate affine evaluations against matrix products for vectors and broadcast stacks.
        shapes = (((3,), (3,)), ((2, 3), (3,)), ((3,), (3, 4)),
                  ((2, 1, 2, 3), (3, 3, 4)), ((3,), (2, 3, 4)), ((2, 0), (0, 3)), ((0, 3), (3, 2)))
        for left, right in shapes:
            for symbolic_left in (True, False):
                with self.subTest(left=left, right=right, symbolic_left=symbolic_left):
                    a = torch.arange(torch.Size(left).numel()).reshape(left)
                    b = torch.arange(torch.Size(right).numel()).reshape(right)-2
                    shape, values = (left, a) if symbolic_left else (right, b)
                    x = ns.Tensor('x', shape=shape)
                    expression = ns.MatMul(x+ns.Literal('0.1'), b) if symbolic_left else ns.MatMul(a, x+ns.Literal('0.1'))
                    form = Extractor()(expression)
                    actual = [float(cell.offset+sum(coefficient*int(values.flatten()[index])
                              for (_, index), coefficient in cell.terms.items())) for cell in form.cells]
                    expected = (a.double()+0.1)@b.double() if symbolic_left else a.double()@(b.double()+0.1)
                    torch.testing.assert_close(torch.tensor(actual, dtype=torch.float64).reshape(form.shape), expected)
                    self.assertTrue(all(isinstance(cell.offset, Fraction) for cell in form.cells))

    def test_nonlinear_fallback(self):
        # Preserve genuinely bilinear products as graph computations rather than treating them as affine.
        x, y = ns.Tensor('x', shape=(3,)), ns.Tensor('y', shape=(3,))
        expression = ns.MatMul(x, y)
        extractor = Extractor()
        form = extractor(expression)
        self.assertEqual(form.cells[0].terms, {(id(expression), 0): Fraction(1)})

    def test_shared_competitors(self):
        # Pack matrix-form competing-class predicates into one graph with independent objective rows.
        x = ns.Tensor('x', shape=(3,))
        specification = ns.Specification(ns.In(x, ns.Box([-1]*3, [1]*3)),
            ns.Or(ns.All(ns.MatMul([[1, -1, 0]], x) <= 0),
                  ns.All(ns.MatMul([[1, 0, -1]], x) <= 0)))
        batches = list(groups(specification, replace(DEFAULTS, dtype='float32'), Budget(None)))
        self.assertEqual(len(batches), 1)
        self.assertEqual(len(batches[0]), 2)
        self.assertEqual(set(batches[0][0].atoms), {id(x)})
