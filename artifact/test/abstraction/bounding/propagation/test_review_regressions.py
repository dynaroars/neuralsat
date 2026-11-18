from dataclasses import replace
import unittest
import torch
from neuralsat.settings import DEFAULTS
from neuralsat.abstraction.bounding.intervals.bounds import Bounds
from neuralsat.abstraction.operators.conversion import from_module
from neuralsat.abstraction.operators import Linear, ReLU, Add
from neuralsat.abstraction.representation.graph.structure import Graph, Node
from neuralsat.abstraction.bounding.polynomial.engine import difference_bound
from neuralsat.compiler.relaxation.objectives import ClassDifferenceRows


class ReviewRegressionTests(unittest.TestCase):
    # Guard against signed interpolation bounds, dense objective expansion, and chain-only polynomial propagation.
    def setUp(self):
        # Configure deterministic GPU tensors for independent concrete comparisons.
        self.options = {'device': DEFAULTS.device, 'dtype': torch.float64}
        torch.manual_seed(DEFAULTS.test_seed)

    def test_bicubic_intervals_cover_overshoot(self):
        # Enclose bicubic extrema caused by negative interpolation coefficients.
        model = torch.nn.Upsample(scale_factor=2, mode='bicubic', align_corners=False)
        operator = from_module(model)
        lower = torch.zeros(1, 1, 2, 2, **self.options)
        bounds = operator.interval(Bounds(lower, lower+1))
        value = model(torch.tensor([[[[0., 1.], [0., 1.]]]], **self.options))
        self.assertLess(value.min().item(), 0)
        self.assertGreater(value.max().item(), 1)
        self.assertTrue((bounds.lower <= value).all())
        self.assertTrue((value <= bounds.upper).all())

    def test_class_objectives_are_generated_in_chunks(self):
        # Generate the first rows of a large specification without allocating its full objective identity.
        rows = ClassDifferenceRows((10000, 10), 2, 5, 3)
        reference = torch.zeros(1, 10000, 10, **self.options)
        first = next(rows.chunks(reference))
        self.assertEqual(tuple(first.shape), (1, 3, 10000, 10))
        self.assertEqual(int((first != 0).sum()), 6)
        self.assertEqual(float(first[0, 2, 2, 2]), 1)
        self.assertEqual(float(first[0, 2, 2, 5]), -1)

    def test_polynomial_bounds_batched_residual_executions(self):
        # Compare polynomial DAG bounds against independently evaluated paired residual outputs.
        a = torch.tensor([[1., -.4], [.3, .8]], **self.options)
        b = torch.tensor([[.7, -.2], [-.1, .9]], **self.options)
        bias = torch.tensor([.2, -.1], **self.options)
        graph = Graph(('x',), (Node('z', Linear(a, bias), ('x',)), Node('h', ReLU(), ('z',)),
                               Node('branch', Linear(b, -bias), ('h',)), Node('join', Add(), ('branch', 'x')),
                               Node('out', ReLU(), ('join',))))
        low = torch.tensor([[-1., -1.], [-.3, -.8]], **self.options)
        high = low+1.5
        left = torch.tensor([[[1., -.4], [-.2, 1.]]], **self.options).expand(2, -1, -1)
        right = -left*.4+torch.tensor([[[.2, -.1], [.1, .3]]], **self.options)
        result = difference_bound(graph, {'x': Bounds(low, high)}, left, right, .2)
        x = low[:, None]+torch.rand(2, 128, 2, **self.options)*(high-low)[:, None]
        y = torch.maximum(low[:, None], torch.minimum(high[:, None], x+(torch.rand_like(x)*2-1)*.2))
        fx = ((x @ a.T+bias).relu() @ b.T-bias+x).relu()
        fy = ((y @ a.T+bias).relu() @ b.T-bias+y).relu()
        actual = torch.einsum('bqn,bsn->bqs', left, fx)+torch.einsum('bqn,bsn->bqs', right, fy)
        self.assertTrue((actual <= result.upper[..., None]+DEFAULTS.test_tolerance).all())
        self.assertTrue(torch.isfinite(result.upper).all())
