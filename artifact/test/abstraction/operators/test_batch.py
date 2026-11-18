import unittest
import torch
from neuralsat.abstraction import Bounds
from neuralsat.abstraction.operators import Conv2d
from neuralsat.abstraction.operators.batch import BatchLift
from neuralsat.abstraction.representation.wedges import SparseWedge
from neuralsat.abstraction.representation.wedges.state import dense as materialize
from neuralsat.settings import DEFAULTS


class BatchLiftTests(unittest.TestCase):
    # Group regression checks for batch lift behavior.
    def test_sparse_and_dense_wedges_keep_both_batch_axes(self):
        # Check sparse and dense wedges keep both batch axes.
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is required.')
        torch.manual_seed(DEFAULTS.test_seed)
        options = {'device': DEFAULTS.device, 'dtype': getattr(torch, DEFAULTS.dtype)}
        module = torch.nn.Conv2d(2, 4, 3, padding=1, stride=2, groups=2).to(**options)
        operator = BatchLift(Conv2d(module))
        lower = torch.randn(2, 3, 2, 5, 7, **options)
        bounds = Bounds(lower, lower+1)
        output = operator.interval(bounds)
        wedge = torch.randn(2, 5, *output.lower.shape[1:], **options)
        dense, dense_bias = operator.backward(wedge, (bounds,), None)
        sparse, sparse_bias = operator.sparse_backward(SparseWedge.from_dense(wedge), (bounds,), None)
        torch.testing.assert_close(materialize(sparse[0]), dense[0])
        torch.testing.assert_close(sparse_bias, dense_bias)
        points = lower+torch.rand_like(lower)
        actual = module(points.flatten(0, 1)).reshape_as(output.lower)
        actual_objective = (actual[:, None]*wedge).flatten(2).sum(-1)
        self.assertTrue((actual_objective >= bounds.minimum(dense[0])+dense_bias-DEFAULTS.test_tolerance).all())
