import unittest
import torch
from neuralsat.abstraction.bounding.intervals.bounds import Bounds
from neuralsat.abstraction.bounding.propagation.signs import split
from neuralsat.abstraction.operators.activation.relu import ReLU
from neuralsat.abstraction.representation.wedges.sparse import SparseWedge


class SignTests(unittest.TestCase):
    # Preserve affine forward values while choosing one consistent derivative at a zero coefficient.
    def setUp(self):
        # Require the same CUDA execution path used by verification bounds.
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required.')

    def test_zero_has_only_positive_derivative(self):
        # Differentiate the selected positive branch instead of summing both branch slopes at zero.
        value = torch.tensor([-2., 0., 3.], device='cuda', requires_grad=True)
        positive, negative = split(value)
        torch.testing.assert_close(positive, value.clamp(min=0))
        torch.testing.assert_close(negative, value.clamp(max=0))
        (3*positive+5*negative).sum().backward()
        torch.testing.assert_close(value.grad, value.new_tensor([5., 3., 3.]))
        positive, negative = split(value.new_tensor([-torch.inf, torch.inf]))
        self.assertFalse(bool(torch.isnan(positive).any() | torch.isnan(negative).any()))

    def test_dense_stable_and_unstable_relu(self):
        # Keep the identity derivative for stable ReLU and the lower relaxation derivative for an unstable zero coefficient.
        for low, high, expected in ((1., 2., 1.), (-1., 2., .3)):
            lower = torch.tensor([[low]], device='cuda')
            bounds = Bounds(lower, torch.full_like(lower, high))
            coefficient = torch.zeros(1, 1, 1, device='cuda', requires_grad=True)
            (result,), bias = ReLU().backward(coefficient, (bounds,), torch.full_like(coefficient, .3))
            (result.sum()+bias.sum()).backward()
            torch.testing.assert_close(coefficient.grad, torch.full_like(coefficient, expected))

    def test_sparse_stored_zero_matches_dense_derivative(self):
        # Retain the zero-coordinate gradient in sparse storage used by split multiplier optimization.
        values = torch.zeros(1, device='cuda', requires_grad=True)
        indices = torch.zeros(3, 1, device='cuda', dtype=torch.long)
        wedge = SparseWedge(torch.sparse_coo_tensor(indices, values, (1, 1, 1), check_invariants=True), (1,))
        lower = torch.tensor([[-1.]], device='cuda')
        result, bias = wedge.relu(Bounds(lower, lower+3), torch.full((1, 1, 1), .3, device='cuda'))
        (result.dense().sum()+bias.sum()).backward()
        torch.testing.assert_close(values.grad, values.new_full((1,), .3))
