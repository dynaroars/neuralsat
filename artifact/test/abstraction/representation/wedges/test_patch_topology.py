import unittest
import torch
from neuralsat.abstraction.bounding.intervals.bounds import Bounds
from neuralsat.abstraction.operators import ReLU
from neuralsat.abstraction.representation.wedges.geometry import scope
from neuralsat.abstraction.representation.wedges.patch import PatchWedge
from neuralsat.abstraction.representation.wedges.patch.rules import rectifier
from neuralsat.abstraction.representation.wedges.patch.topology import positions, PatchGeometry


class PatchTopologyTests(unittest.TestCase):
    # Check bounded coordinate reuse without retaining coefficients or altering their gradients.
    def setUp(self):
        # Require CUDA and create padded patches with distinct origins in each verification batch.
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required; CPU fallback prohibited.')
        self.origins = torch.tensor([[[-1, 0], [1, 2]], [[0, -1], [2, 3]]], device='cuda')
        self.patch_shape, self.feature_shape = (2, 2, 2, 3, 3), (2, 4, 5)

    def test_reuse_mutation_and_distinct_origins(self):
        # Reuse unchanged origin maps and invalidate every mutated or separately allocated coordinate source.
        with scope(100000) as cache:
            first = positions(self.origins, self.patch_shape, self.feature_shape)
            repeated = positions(self.origins, self.patch_shape, self.feature_shape)
            self.assertIs(first[0], repeated[0])
            self.assertIs(first[1], repeated[1])
            separate = positions(self.origins.clone(), self.patch_shape, self.feature_shape)
            self.assertIsNot(first[0], separate[0])
            torch.testing.assert_close(first[0], separate[0])
            self.origins.add_(1)
            changed = positions(self.origins, self.patch_shape, self.feature_shape)
            self.assertIsNot(first[0], changed[0])
            self.assertFalse(torch.equal(first[0], changed[0]))
            self.assertTrue(all(value.source.dtype == torch.int64 and not value.indices.requires_grad
                                and value.valid.dtype == torch.bool for value in cache.entries.values()))
        with scope(100000) as cache:
            self.assertEqual(len(cache.entries), 0)

    def test_storage_budget_and_stride_identity(self):
        # Account for large retained origin storage and distinguish overlapping strided coordinate views.
        storage = torch.zeros(1000, device='cuda', dtype=torch.int64)
        origins = storage[:8].reshape(2, 2, 2)
        with scope(1000) as cache:
            indices, valid = positions(origins, self.patch_shape, self.feature_shape)
            self.assertGreater(PatchGeometry(origins, indices, valid).bytes, 1000)
            self.assertEqual(len(cache.entries), 0)
        with scope(0) as cache:
            positions(self.origins, self.patch_shape, self.feature_shape)
            self.assertEqual(len(cache.entries), 0)
        with scope(100000) as cache:
            a = positions(self.origins, self.patch_shape, self.feature_shape)
            b = positions(self.origins.transpose(0, 1), self.patch_shape, self.feature_shape)
            self.assertIsNot(a[0], b[0])
            self.assertEqual(len(cache.entries), 2)
            self.assertEqual(cache.bytes, sum(value.bytes for value in cache.entries.values()))

    def test_rectifier_values_and_gradients(self):
        # Preserve local bound coefficients and slope gradients with cached padding and gather coordinates.
        coefficients = torch.randn(self.patch_shape, device='cuda', dtype=torch.float64, requires_grad=True)
        slope = torch.rand(2, 2, *self.feature_shape, device='cuda', dtype=torch.float64, requires_grad=True)
        bounds = Bounds(-torch.ones(2, *self.feature_shape, device='cuda', dtype=torch.float64),
                        torch.full((2, *self.feature_shape), 2., device='cuda', dtype=torch.float64))
        results, gradients = [], []
        for limit in (0, 100000):
            with scope(limit) as cache:
                (parent,), bias = rectifier(ReLU(), PatchWedge(coefficients, self.origins, self.feature_shape), (bounds,), slope)
                result = parent.dense().sum()+bias.sum()
                results.append(result)
                gradients.append(torch.autograd.grad(result, (coefficients, slope)))
                if limit:
                    self.assertEqual(len(cache.entries), 1)
        torch.testing.assert_close(results[0], results[1])
        for first, second in zip(*gradients, strict=True):
            torch.testing.assert_close(first, second)
