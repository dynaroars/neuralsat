from dataclasses import replace
import unittest
import torch
from neuralsat.settings import DEFAULTS
from neuralsat.abstraction.bounding.intervals.bounds import Bounds
from neuralsat.abstraction.operators.convolution.conv import Conv2d
from neuralsat.abstraction.bounding.optimization.policy import scope
from neuralsat.abstraction.representation.wedges.sparse import SparseWedge
from neuralsat.abstraction.representation.wedges.batch import merge, restore
from neuralsat.abstraction.representation.wedges.geometry import Geometry, GeometryCache, current
from neuralsat.abstraction.representation.wedges.convolution_geometry import topology


class GeometryTests(unittest.TestCase):
    # Check cached sparse topology against dense CUDA propagation and generic model-batch reshaping.
    def setUp(self):
        # Build grouped, strided, dilated convolution fixtures on the authorized GPU.
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required; CPU fallback prohibited.')
        torch.manual_seed(DEFAULTS.test_seed)
        self.operator = Conv2d(torch.nn.Conv2d(4, 4, 3, stride=2, padding=2, dilation=2, groups=2).cuda().double())
        lower = torch.zeros(2, 4, 16, 16, device='cuda', dtype=torch.float64)
        self.bounds = Bounds(lower, lower+1)
        self.output = self.operator.interval(self.bounds)

    def test_duplicate_values_and_repeated_gradients(self):
        # Preserve duplicate-coordinate sums and gradients while reusing maps across changed values.
        indices = torch.tensor([[0, 0, 0, 1], [0, 0, 0, 1], [20, 20, 21, 150]], device='cuda')
        values = torch.randn(4, device='cuda', dtype=torch.float64, requires_grad=True)
        source = SparseWedge(torch.sparse_coo_tensor(indices, values, (2, 2, self.output.lower[0].numel())),
                             tuple(self.output.lower.shape[1:]))
        with scope(DEFAULTS):
            geometry = topology(source, self.operator, self.bounds)
            for factor in (1., -.7):
                tensor = torch.sparse_coo_tensor(source.tensor.indices(), source.tensor.values()*factor,
                                                 source.tensor.shape, is_coalesced=True)
                changed = SparseWedge(tensor, source.feature_shape)
                self.assertIs(topology(changed, self.operator, self.bounds), geometry)
                actual, bias = changed.convolution(self.operator, self.bounds)
                (expected,), expected_bias = self.operator.backward(changed.dense(), (self.bounds,), None)
                torch.testing.assert_close(actual.dense(), expected)
                torch.testing.assert_close(bias, expected_bias)
                gradient, = torch.autograd.grad(actual.dense().square().sum()+bias.square().sum(), values, retain_graph=True)
                reference, = torch.autograd.grad(expected.square().sum()+expected_bias.square().sum(), values, retain_graph=True)
                torch.testing.assert_close(gradient, reference)
            self.assertLessEqual(current().bytes, DEFAULTS.sparse_geometry_cache_bytes)
            self.assertTrue(all(not tensor.requires_grad for tensor in geometry.__dict__.values()))
        self.assertIsNone(current())
        with scope(replace(DEFAULTS, sparse_geometry_cache_bytes=0)):
            uncached, _ = source.convolution(self.operator, self.bounds)
            self.assertEqual(current().bytes, 0)
            self.assertFalse(current().entries)
            (expected,), _ = self.operator.backward(source.dense(), (self.bounds,), None)
            torch.testing.assert_close(uncached.dense(), expected)

    def test_batch_transforms_preserve_coefficients(self):
        # Preserve arbitrary model batches and avoid rebuilding coordinates for a singleton model batch.
        for size in (1, 3):
            dense = torch.randn(2, 4, size, 2, 3, device='cuda', dtype=torch.float64)
            sparse = SparseWedge.from_dense(dense)
            merged = merge(sparse)
            restored = restore(merged, 2, size)
            torch.testing.assert_close(merged.dense(), merge(dense))
            torch.testing.assert_close(restored.dense(), dense)
            if size == 1:
                self.assertIs(merged.tensor, sparse.tensor)
                self.assertIs(restored.tensor, sparse.tensor)

    def test_storage_budget_and_replacement(self):
        # Count retained backing storage and replace an existing key without charging it twice.
        allocation = torch.zeros(1000, dtype=torch.long, device='cuda')
        view = allocation[:1]
        geometry = Geometry(view, view, view, view, view, view)
        self.assertEqual(geometry.bytes, 6*allocation.untyped_storage().nbytes())
        cache = GeometryCache(geometry.bytes)
        cache.put('same', geometry)
        cache.put('same', geometry)
        self.assertEqual(cache.bytes, geometry.bytes)
        cache.put('next', geometry)
        self.assertEqual(tuple(cache.entries), ('next',))

    def test_index_mutation_invalidates_cached_map(self):
        # Rebuild topology when a source sparse tensor changes coordinates without changing allocation.
        indices = torch.tensor([[0], [0], [20]], device='cuda')
        source = SparseWedge(torch.sparse_coo_tensor(indices, torch.ones(1, device='cuda'),
                             (2, 2, self.output.lower[0].numel())), tuple(self.output.lower.shape[1:]))
        with scope(DEFAULTS):
            before = topology(source, self.operator, self.bounds)
            source.tensor._indices()[2].add_(1)
            after = topology(source, self.operator, self.bounds)
            self.assertIsNot(before, after)
            self.assertFalse(torch.equal(before.positions, after.positions))
