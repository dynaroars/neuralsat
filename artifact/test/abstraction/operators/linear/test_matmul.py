import unittest
import torch
from neuralsat.settings import DEFAULTS
from neuralsat.abstraction import Bounds
from neuralsat.abstraction.operators.linear.matmul import MatMul


class MatMulTests(unittest.TestCase):
    # Validate vector promotion, feature broadcasting, and affine bounds.
    def setUp(self):
        # Allocate reproducible operands on the configured test GPU.
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is required.')
        torch.manual_seed(DEFAULTS.test_seed)
        self.options = {'device': DEFAULTS.device, 'dtype': getattr(torch, DEFAULTS.dtype)}
        self.shapes = (((4,), (4,)), ((3, 4), (4,)), ((4,), (4, 5)),
                       ((3, 4), (4, 5)), ((2, 3, 4), (4, 5)),
                       ((3, 4), (2, 4, 5)), ((2, 1, 3, 4), (3, 4, 5)),
                       ((4,), (2, 4, 5)), ((2, 3, 4), (4,)))

    def test_point_products(self):
        # Compare each logical product to PyTorch without broadcasting the verifier batch.
        for batch in (1, 3):
            for left_shape, right_shape in self.shapes:
                with self.subTest(batch=batch, left=left_shape, right=right_shape):
                    left = torch.randn(batch, *left_shape, **self.options)
                    right = torch.randn(batch, *right_shape, **self.options)
                    actual = torch.stack([x@y for x, y in zip(left, right)])
                    result = MatMul().interval(Bounds(left, left), Bounds(right, right))
                    torch.testing.assert_close(result.lower, actual)
                    torch.testing.assert_close(result.upper, actual)

    def test_relaxations(self):
        # Check interval containment and CROWN lower bounds for varying broadcast operands.
        for batch in (1, 3):
            for left_shape, right_shape in self.shapes:
                with self.subTest(batch=batch, left=left_shape, right=right_shape):
                    left = torch.randn(batch, *left_shape, **self.options)
                    right = torch.randn(batch, *right_shape, **self.options)
                    bounds = (Bounds(left, left+1), Bounds(right, right+1))
                    operator = MatMul()
                    interval = operator.interval(*bounds)
                    wedge = torch.randn(batch, 7, *interval.lower.shape[1:], **self.options)
                    slope = operator.initialize_slope(bounds, 7).uniform_()
                    for parameters in (None, slope):
                        parents, bias = operator.backward(wedge, bounds, parameters)
                        for parent, original in zip(parents, bounds):
                            self.assertEqual(parent.shape, (batch, 7, *original.lower.shape[1:]))
                        lower = bias+sum(value.minimum(weight) for value, weight in zip(bounds, parents))
                        for _ in range(8):
                            x, y = left+torch.rand_like(left), right+torch.rand_like(right)
                            output = torch.stack([a@b for a, b in zip(x, y)])
                            self.assertTrue((output >= interval.lower-DEFAULTS.test_tolerance).all())
                            self.assertTrue((output <= interval.upper+DEFAULTS.test_tolerance).all())
                            actual = (output[:, None]*wedge).reshape(batch, 7, -1).sum(-1)
                            self.assertTrue((actual >= lower-DEFAULTS.test_tolerance).all())

    def test_invalid_shapes(self):
        # Reject scalar operands, mismatched matrix dimensions, and unequal verifier batches.
        for left_shape, right_shape in (((2,), (2, 4)), ((2, 3), (2, 4)), ((1, 3), (2, 3))):
            left = torch.zeros(left_shape, **self.options)
            right = torch.zeros(right_shape, **self.options)
            with self.assertRaises(ValueError):
                MatMul().interval(Bounds(left, left), Bounds(right, right))
