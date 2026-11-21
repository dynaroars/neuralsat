from dataclasses import replace
import unittest
import torch
from neuralsat.settings import DEFAULTS
from neuralsat.abstraction import Bounds, from_sequential, propagate, optimize
from neuralsat.abstraction.constraints.affine.nodes import NodeConstraint


class MultiplierRateTests(unittest.TestCase):
    # Check independent multiplier steps against an exactly solvable constrained linear bound.
    def test_multiplier_rate_reaches_exact_constrained_minimum(self):
        # Minimize x on [-1, 1] with x >= 0, whose exact lower bound is zero.
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required.')
        graph = from_sequential(torch.nn.Sequential(torch.nn.Identity()).cuda())
        prototype = torch.ones(1, 1, device='cuda', dtype=torch.float64)
        values = propagate(graph, {'input': Bounds(-prototype, prototype)})
        objective = {graph.nodes[-1].name: prototype[:, None]}
        constraint = NodeConstraint('positive', 'input', prototype, sign=-1)
        options = replace(DEFAULTS, slope_iterations=2, slope_learning_rate=.001, optimize_intermediate=False)
        ordinary = optimize(graph, values, objective, (constraint,), settings=options)
        separate = optimize(graph, values, objective, (constraint,),
                            settings=replace(options, multiplier_learning_rate=1.))
        self.assertLess(float(ordinary.lower), -.99)
        self.assertGreater(float(separate.lower), -1e-6)
        self.assertLessEqual(float(separate.lower), 0.)
        self.assertAlmostEqual(float(separate.state.beta['positive']), 1., places=6)

    def test_invalid_rate(self):
        # Reject rates that cannot perform ascent on the constrained bound.
        for rate in (0., -1., float('inf'), float('nan')):
            with self.assertRaises(ValueError):
                replace(DEFAULTS, multiplier_learning_rate=rate)
