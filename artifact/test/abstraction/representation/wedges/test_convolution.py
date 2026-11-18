from dataclasses import replace
import unittest
import torch
from neuralsat.settings import DEFAULTS
from neuralsat.abstraction.bounding.intervals.bounds import Bounds
from neuralsat.abstraction.operators.convolution.conv import Conv2d
from neuralsat.abstraction.representation.wedges.sparse import SparseWedge
from neuralsat.abstraction.representation.wedges.convolution import prefer_dense
from neuralsat.abstraction.representation.wedges.state import retain
from neuralsat.abstraction.representation.graph.structure import Graph, Node
from neuralsat.abstraction.bounding.optimization.optimizer import optimize
from neuralsat.abstraction.bounding.optimization.policy import current, scope
from neuralsat.abstraction.bounding.propagation.probe import fixed
from neuralsat.abstraction.representation.state.cache import BoundCache


class ConvolutionWedgeTests(unittest.TestCase):
    # Compare memory-selected convolution representations and their differentiable coefficients.
    def setUp(self):
        # Construct a grouped strided dilated convolution entirely on CUDA.
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required.')
        torch.manual_seed(DEFAULTS.test_seed)
        module = torch.nn.Conv2d(4, 4, 3, stride=2, padding=2, dilation=2, groups=2).cuda().double()
        self.operator = Conv2d(module)
        lower = torch.zeros(2, 4, 16, 16, device='cuda', dtype=torch.float64)
        self.bounds = Bounds(lower, lower+1)
        self.output = self.operator.interval(self.bounds).lower

    def __compare(self, dense):
        # Check both coefficient values and gradients against direct CUDA convolution backward.
        shape = (2, 3, self.output[0].numel())
        coordinates = torch.cartesian_prod(*(torch.arange(size, device='cuda') for size in shape)).T
        if not dense:
            coordinates = coordinates[:, :1]
        values = torch.randn(coordinates.shape[1], device='cuda', dtype=torch.float64, requires_grad=True)
        wedge = SparseWedge(torch.sparse_coo_tensor(coordinates, values, shape), tuple(self.output.shape[1:]))
        self.assertEqual(prefer_dense(wedge, self.operator, self.bounds), dense)
        actual, intercept = wedge.convolution(self.operator, self.bounds)
        self.assertEqual(isinstance(actual, torch.Tensor), dense)
        materialized = actual if dense else actual.dense()
        (expected,), bias = self.operator.backward(wedge.dense(), (self.bounds,), None)
        torch.testing.assert_close(materialized, expected)
        torch.testing.assert_close(intercept, bias)
        actual_gradient, = torch.autograd.grad(materialized.square().sum()+intercept.square().sum(), values, retain_graph=True)
        expected_gradient, = torch.autograd.grad(expected.square().sum()+bias.square().sum(), values)
        torch.testing.assert_close(actual_gradient, expected_gradient)
        if not dense:
            self.assertTrue(prefer_dense(wedge, self.operator, self.bounds,
                                        replace(DEFAULTS, sparse_convolution_max_bytes=1)))

    def test_sparse_local_convolution(self):
        # Keep genuinely sparse local objectives without changing convolution values or gradients.
        self.__compare(False)

    def test_dense_expansion_fallback(self):
        # Avoid large COO expansion while preserving grouped convolution values and gradients.
        self.__compare(True)

    def test_retention_across_representation_changes(self):
        # Preserve matching historical rows when convolution switches coefficient representation.
        current = torch.arange(24, device='cuda', dtype=torch.float64).reshape(2, 3, 4)
        best = -current
        mask = torch.tensor([[True, False, True], [False, True, False]], device='cuda')
        expected = retain(current, best, mask)
        torch.testing.assert_close(retain(current, SparseWedge.from_dense(best), mask), expected)
        torch.testing.assert_close(retain(SparseWedge.from_dense(current), best, mask), expected)

    def test_optimizer_honors_task_local_memory_cap(self):
        # Observe actual convolution propagation switch representation under the optimizer's settings.
        graph = Graph(('x',), (Node('y', self.operator, ('x',)),))
        bounds = {'x': self.bounds, 'y': self.operator.interval(self.bounds)}
        indices = torch.zeros((3, 1), device='cuda', dtype=torch.long)
        tensor = torch.sparse_coo_tensor(indices, self.output.new_ones(1), (2, 1, self.output[0].numel()))
        objective = SparseWedge(tensor, tuple(self.output.shape[1:]))
        ordinary = optimize(graph, bounds, {'y': objective}, settings=DEFAULTS)
        capped = optimize(graph, bounds, {'y': objective},
                          settings=replace(DEFAULTS, sparse_convolution_max_bytes=1))
        self.assertIsInstance(ordinary.result.input_wedges['x'], SparseWedge)
        self.assertIsInstance(capped.result.input_wedges['x'], torch.Tensor)
        torch.testing.assert_close(capped.result.lower, ordinary.result.lower)
        probe = fixed(graph, bounds, {'y': objective}, BoundCache(), ('test',),
                      replace(DEFAULTS, sparse_convolution_max_bytes=1), None)
        self.assertIsInstance(probe.input_wedges['x'], torch.Tensor)
        torch.testing.assert_close(probe.lower, ordinary.result.lower)
        self.assertIs(current(), DEFAULTS)

    def test_policy_restores_nested_and_failed_scopes(self):
        # Keep nested solver policies isolated and restore the enclosing policy after exceptions.
        outer = replace(DEFAULTS, sparse_convolution_max_bytes=2)
        inner = replace(DEFAULTS, sparse_convolution_max_bytes=1)
        with scope(outer):
            self.assertIs(current(), outer)
            with self.assertRaises(RuntimeError):
                with scope(inner):
                    self.assertIs(current(), inner)
                    raise RuntimeError('scope test')
            self.assertIs(current(), outer)
        self.assertIs(current(), DEFAULTS)
