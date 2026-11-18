import unittest
import torch
from neuralsat.settings import DEFAULTS
from neuralsat.abstraction import Bounds, BoundState, backward, from_sequential, refine
from neuralsat.abstraction.bounding.polynomial import difference_bound
from neuralsat.abstraction.representation.wedges import SparseWedge
from neuralsat.abstraction.representation.wedges.state import dense as materialize


class ExtendedTests(unittest.TestCase):
    # Group regression checks for extended behavior.
    def setUp(self):
        # Create the fixtures and execution settings used by this group of regression tests.
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required.')
        torch.manual_seed(DEFAULTS.test_seed)
        self.options = {'device': DEFAULTS.device, 'dtype': getattr(torch, DEFAULTS.dtype)}

    def test_polynomial_batch_and_samples(self):
        # Check polynomial batch and samples.
        model = torch.nn.Sequential(torch.nn.Linear(2, 3), torch.nn.ReLU(), torch.nn.Linear(3, 2), torch.nn.ReLU(), torch.nn.Linear(2, 1)).to(**self.options)
        graph = from_sequential(model)
        lower = torch.full((3, 2), -1., **self.options)
        upper = torch.ones_like(lower)
        coefficient = torch.ones(3, 1, 1, **self.options)
        result = difference_bound(graph, {'input': Bounds(lower, upper)}, coefficient, -coefficient, 0.1)
        for index in range(3):
            single = difference_bound(graph, {'input': Bounds(lower[index:index+1], upper[index:index+1])}, coefficient[index:index+1], -coefficient[index:index+1], 0.1)
            torch.testing.assert_close(result.upper[index:index+1], single.upper)
        x = lower + torch.rand(100, 3, 2, **self.options)*2
        y = (x+torch.rand_like(x)*0.2-0.1).clamp(-1, 1)
        actual = model(x)-model(y)
        self.assertTrue((actual <= result.upper[None]+DEFAULTS.test_tolerance).all())
        zero = difference_bound(graph, {'input': Bounds(lower, upper)}, coefficient, -coefficient, 0.)
        torch.testing.assert_close(zero.upper, torch.zeros_like(zero.upper))

    def test_sparse_convolution(self):
        # Check sparse convolution.
        model = torch.nn.Sequential(torch.nn.Conv2d(2, 4, 3, stride=2, padding=1, groups=2), torch.nn.ReLU(), torch.nn.Conv2d(4, 2, 2)).to(**self.options)
        graph = from_sequential(model)
        lower = torch.rand(2, 2, 5, 5, **self.options)-1
        bounds = refine(graph, {'input': Bounds(lower, lower+1)})
        objective = torch.randn(2, 3, 2, 2, 2, **self.options)
        objective[..., 0, 0] = 0
        dense = backward(graph, bounds, {'2': objective}, BoundState())
        sparse = backward(graph, bounds, {'2': SparseWedge.from_dense(objective)}, BoundState())
        torch.testing.assert_close(dense.lower, sparse.lower)
        torch.testing.assert_close(dense.input_wedges['input'], materialize(sparse.input_wedges['input']))
