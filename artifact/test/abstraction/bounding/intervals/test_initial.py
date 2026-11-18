from dataclasses import replace
from unittest.mock import patch
import unittest
import torch
from neuralsat.settings import DEFAULTS
from neuralsat.abstraction import Bounds, from_sequential, propagate, optimize
from neuralsat.abstraction.representation.state.cache import BoundCache
from neuralsat.abstraction.representation.graph.structure import Graph, Node
from neuralsat.abstraction.bounding.intervals.initial import evaluate, parameters
from neuralsat.abstraction.operators import ReLU, PReLU
from neuralsat.abstraction.operators.activation.unary import Unary
from neuralsat.abstraction.operators.activation.convex import Square
from neuralsat.abstraction.operators.batch import BatchLift
from neuralsat.abstraction.bounding.intervals.refinement import refine


class ThirdPosition(Unary):
    # Exercise an operator whose explicit initialization differs from its implicit backward default.
    def __init__(self):
        # Bind the square curve to the custom initialization rule.
        super().__init__(Square())

    def initialize_slope(self, inputs, rows):
        # Initialize a valid square tangent at a non-binary fraction requiring the configured slope cast.
        return super().initialize_slope(inputs, rows).fill_(1/3)


class ThirdReLU(ReLU):
    # Exercise an inherited rectifier capability with a different valid initial lower slope.
    def initialize_slope(self, inputs, rows):
        # Select a non-binary slope whose configured precision must survive the fast path.
        return super().initialize_slope(inputs, rows).fill_(1/3)


class ThirdLift(BatchLift):
    # Exercise an adapter subclass that changes initialization while retaining its wrapped computation.
    def initialize_slope(self, inputs, rows):
        # Override wrapped binary slopes with a valid non-binary rectifier slope.
        return super().initialize_slope(inputs, rows).fill_(1/3)


class InitialBoundTests(unittest.TestCase):
    # Verify state-free initial bounds against zero-step optimization across extensible operator defaults.
    def setUp(self):
        # Require CUDA and separate bound precision from relaxation-parameter precision.
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required; CPU fallback prohibited.')
        self.settings = replace(DEFAULTS, slope_iterations=0, intermediate_iterations=0, optimize_intermediate=False)
        self.lower = torch.tensor([[-1., -2., .1], [-.5, -1., .2]], device='cuda', dtype=torch.float64)
        self.inputs = {'x': Bounds(self.lower, self.lower+3)}

    def test_fallback_precision_and_unrelated_nodes(self):
        # Preserve custom slope initialization and avoid initializing unrelated graph branches.
        custom = ThirdPosition()
        unused = ThirdPosition()
        graph = Graph(('x',), (Node('r', ReLU(), ('x',)), Node('q', custom, ('r',)), Node('unused', unused, ('x',))))
        bounds = propagate(graph, self.inputs)
        objective = {'q': torch.tensor([[[1., -1., .5]]], device='cuda', dtype=torch.float64).expand(2, -1, -1)}
        with patch.object(unused, 'initialize_slope', side_effect=AssertionError('Unrelated initialization')):
            actual = evaluate(graph, bounds, objective, self.settings, None)
            expected = optimize(graph, bounds, objective, settings=self.settings).result
        torch.testing.assert_close(actual.lower, expected.lower, rtol=0, atol=0)
        torch.testing.assert_close(actual.input_wedges['x'], expected.input_wedges['x'], rtol=0, atol=0)
        slope = parameters(custom, (bounds['r'],), 1, self.settings)
        self.assertEqual(slope.dtype, torch.float32)
        self.assertIsNone(parameters(ReLU(), (bounds['x'],), 1, self.settings))

    def test_lifted_rectifier_and_fallback(self):
        # Preserve separate model samples for both implicit binary slopes and explicit custom parameters.
        inputs = {'x': Bounds(self.lower[:, None].expand(-1, 2, -1), (self.lower+3)[:, None].expand(-1, 2, -1))}
        operators = tuple(BatchLift(value) for value in (ReLU(), PReLU(-.2), ThirdPosition(), ThirdReLU()))
        for operator in (*operators, ThirdLift(ReLU())):
            graph = Graph(('x',), (Node('y', operator, ('x',)),))
            bounds = propagate(graph, inputs)
            objective = {'y': torch.ones(2, 2, 2, 3, device='cuda', dtype=torch.float64)}
            actual = evaluate(graph, bounds, objective, self.settings, None)
            expected = optimize(graph, bounds, objective, settings=self.settings).result
            torch.testing.assert_close(actual.lower, expected.lower, rtol=0, atol=0)

    def test_refinement_retains_requested_parameters(self):
        # Bypass optimizer snapshots only when intermediate relaxation state will not be retained.
        torch.manual_seed(DEFAULTS.test_seed)
        model = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.ReLU(), torch.nn.Linear(4, 3), torch.nn.ReLU()).cuda().double()
        graph = from_sequential(model)
        inputs = {graph.inputs[0]: self.inputs['x']}
        with patch('neuralsat.abstraction.bounding.intervals.refinement.optimize', side_effect=AssertionError('Unused optimization')):
            actual = refine(graph, inputs, self.settings)
        cache = BoundCache()
        expected = refine(graph, inputs, replace(self.settings, refine_children=True), cache=cache)
        for name in actual:
            torch.testing.assert_close(actual[name].lower, expected[name].lower)
            torch.testing.assert_close(actual[name].upper, expected[name].upper)
        self.assertTrue(any(key[0] == 'slope' for key in cache.tensors))
