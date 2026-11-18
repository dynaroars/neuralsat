from dataclasses import replace
import unittest
import torch
from neuralsat.abstraction import Bounds, Graph, Node, optimize, propagate
from neuralsat.abstraction.operators import Operator
from neuralsat.settings import DEFAULTS


class WiderParameter(Operator):
    # Expose a nonstandard relaxation parameter range to test operator-owned projection.
    def interval(self, value):
        # Compute interval endpoints for the test operator.
        if (value.lower < 0).any():
            raise ValueError('This test relaxation requires nonnegative inputs.')
        return value

    def initialize_slope(self, inputs, rows):
        # Initialize the example operator's deliberately wider relaxation parameter domain.
        return inputs[0].lower[:, None].expand(-1, rows, -1).new_full(
            (inputs[0].lower.shape[0], rows, inputs[0].lower.shape[1]), 1.5)

    def project_slope(self, slope):
        # Project the example parameters into their operator-defined range.
        slope.clamp_(0, 2)

    def backward(self, wedge, inputs, slope):
        # Propagate the test operator's affine coefficients and intercept.
        return (wedge.clamp(min=0)*slope/2+wedge.clamp(max=0),), wedge.new_zeros(wedge.shape[:2])


class ParameterTests(unittest.TestCase):
    # Group regression checks for parameter behavior.
    def test_optimizer_uses_operator_parameter_domain(self):
        # Check optimizer uses operator parameter domain.
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is required.')
        options = {'device': DEFAULTS.device, 'dtype': getattr(torch, DEFAULTS.dtype)}
        lower = torch.ones(2, 3, **options)
        graph = Graph(('x',), (Node('out', WiderParameter(), ('x',)),))
        values = propagate(graph, {'x': Bounds(lower, lower+1)})
        result = optimize(graph, values, {'out': torch.ones(2, 1, 3, **options)},
                          settings=replace(DEFAULTS, slope_iterations=20))
        torch.testing.assert_close(result.result.lower, torch.full((2, 1), 3., **options))
        self.assertTrue((result.state.slope['out'] > 1).all())
