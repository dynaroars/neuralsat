import unittest
import torch

from neuralsat.settings import DEFAULTS
from neuralsat.abstraction import Bounds, BoundState, Constraint, Graph, Node, backward, from_sequential, optimize, propagate, refine
from neuralsat.abstraction.operators import Add, Linear, ReLU, Scale


class BoundTests(unittest.TestCase):
    # Group regression checks for bound behavior.
    def setUp(self):
        # Create the fixtures and execution settings used by this group of regression tests.
        if not torch.cuda.is_available():
            raise RuntimeError('Abstraction validation requires CUDA; no CPU fallback.')
        torch.manual_seed(DEFAULTS.test_seed)
        self.device = DEFAULTS.device
        self.dtype = getattr(torch, DEFAULTS.dtype)

    def tensor(self, value):
        # Construct a fixture tensor with the test's explicit device and precision.
        return torch.tensor(value, device=self.device, dtype=self.dtype)

    def test_affine_and_residual_cancellation(self):
        # Check affine and residual cancellation.
        layer = Linear(self.tensor([[2., -1.], [1., 3.]]), self.tensor([1., -2.]))
        graph = Graph(('x',), (Node('a', layer, ('x',)), Node('negative', Scale(-1), ('a',)), Node('zero', Add(), ('a', 'negative'))))
        inputs = {'x': Bounds(self.tensor([[-1., 0.], [0., -2.]]), self.tensor([[2., 1.], [3., 4.]]))}
        values = propagate(graph, inputs)
        objective = self.tensor([[[1., -2.]], [[2., 1.]]])
        bound = backward(graph, values, {'a': objective}, BoundState())
        expected = inputs['x'].minimum(objective @ layer.weight) + (objective * layer.bias).sum(-1)
        torch.testing.assert_close(bound.lower, expected)
        zero = backward(graph, values, {'zero': objective}, BoundState())
        torch.testing.assert_close(zero.lower, torch.zeros_like(zero.lower))

    def test_conv_and_relu_samples(self):
        # Check conv and relu samples.
        model = torch.nn.Sequential(torch.nn.Conv2d(1, 2, 3, stride=2, padding=1), torch.nn.ReLU(),
                                    torch.nn.Flatten(), torch.nn.Linear(18, 3)).to(device=self.device, dtype=self.dtype)
        graph = from_sequential(model)
        lower = torch.rand(2, 1, 5, 5, device=self.device, dtype=self.dtype) - 1
        inputs = {'input': Bounds(lower, lower + 1)}
        values = refine(graph, inputs)
        objective = torch.eye(3, device=self.device, dtype=self.dtype)[None].expand(2, -1, -1)
        result = optimize(graph, values, {'3': objective})
        base = backward(graph, values, {'3': objective}, BoundState())
        self.assertTrue((result.result.lower >= base.lower - DEFAULTS.test_tolerance).all())
        samples = lower[None] + torch.rand(20, *lower.shape, device=self.device, dtype=self.dtype)
        outputs = model(samples.flatten(0, 1)).reshape(20, 2, 3)
        self.assertTrue((outputs >= result.result.lower[None] - DEFAULTS.test_tolerance).all())
        children = torch.tensor([0, 0, 1, 1], device=self.device)
        child_inputs = {name: value.select(children) for name, value in inputs.items()}
        child_bounds = refine(graph, child_inputs)
        child = optimize(graph, child_bounds, {'3': objective.index_select(0, children)}, warm_state=result.state.select(children))
        self.assertTrue((child.result.lower >= result.result.lower.index_select(0, children) - DEFAULTS.test_tolerance).all())

    def test_lagrangian_constraint(self):
        # Check lagrangian constraint.
        graph = Graph(('x',), ())
        values = {'x': Bounds(self.tensor([[-1.]]), self.tensor([[1.]]))}
        constraint = Constraint('positive', {'x': self.tensor([[[-1.]]])}, self.tensor([[0.]]))
        state = BoundState(beta={'positive': self.tensor([[[1.]]])})
        result = backward(graph, values, {'x': self.tensor([[[1.]]])}, state, (constraint,))
        torch.testing.assert_close(result.lower, self.tensor([[0.]]))

    def test_shared_calls_cancel(self):
        # Check shared calls cancel.
        graph = Graph(('x',), (Node('a', ReLU(), ('x',)), Node('b', ReLU(), ('x',))))
        values = propagate(graph, {'x': Bounds(self.tensor([[-1.]]), self.tensor([[1.]]))})
        objective = self.tensor([[[1.]]])
        result = backward(graph, values, {'a': objective, 'b': -objective}, BoundState())
        self.assertTrue((result.lower <= 0).all())

    def test_paired_relu_quadratic(self):
        # Check paired relu quadratic.
        from neuralsat.abstraction.bounding.propagation.diffpoly import relu_difference
        left = Bounds(self.tensor([[-1., 1., -3.]]), self.tensor([[2., 3., -1.]]))
        right = Bounds(self.tensor([[-1., 1., -3.]]), self.tensor([[2., 3., -1.]]))
        difference = Bounds(self.tensor([[-0.1, -0.1, -0.1]]), self.tensor([[0.1, 0.1, 0.1]]))
        relaxation = relu_difference(left, right, difference, curvature=0.5)
        result = relaxation.concretize(left, right, difference)
        points = left.lower[None] + torch.rand(100, *left.lower.shape, device=self.device, dtype=self.dtype) * (left.upper-left.lower)[None]
        nearby = (points + torch.rand_like(points) * 0.2 - 0.1).clamp(left.lower, left.upper)
        actual = points.relu() - nearby.relu()
        self.assertTrue((actual >= result.lower - DEFAULTS.test_tolerance).all())
        self.assertTrue((actual <= result.upper + DEFAULTS.test_tolerance).all())
