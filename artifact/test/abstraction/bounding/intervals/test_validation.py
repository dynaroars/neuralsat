import unittest
import torch
from neuralsat.abstraction.bounding.intervals.bounds import Bounds


class BoundsValidationTests(unittest.TestCase):
    # Preserve public data validation while allowing structural copies of validated endpoints.
    def setUp(self):
        # Require CUDA for the same interval construction paths used during neural bounding.
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is required; CPU fallback is prohibited.')

    def test_invalid_values_are_rejected(self):
        # Reject nonfinite and reversed computed intervals through the ordinary public constructor.
        lower = torch.zeros(2, 3, device='cuda')
        for upper in (torch.full_like(lower, float('inf')), torch.full_like(lower, float('nan')), lower-1):
            with self.subTest(upper=upper), self.assertRaises(ValueError):
                Bounds(lower, upper)

    def test_copy_preserves_gradients_and_structure(self):
        # Preserve autograd and tensor storage while avoiding repeated value checks for validated endpoints.
        lower = torch.zeros(2, 3, device='cuda', requires_grad=True)
        source = Bounds(lower, lower+1)
        copied = Bounds.from_validated(source.lower, source.upper)
        self.assertIs(copied.lower, source.lower)
        self.assertIs(copied.upper, source.upper)
        copied.upper.sum().backward()
        torch.testing.assert_close(lower.grad, torch.ones_like(lower))
        selected = source.select(torch.tensor([1, 0, 1], device='cuda'))
        torch.testing.assert_close(selected.lower, source.lower[[1, 0, 1]])
        with self.assertRaises(ValueError):
            Bounds.from_validated(source.lower, source.upper[:, :1])
        with self.assertRaises(ValueError):
            Bounds.from_validated(source.lower, source.upper.double())
