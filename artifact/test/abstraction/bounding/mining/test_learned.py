from dataclasses import replace
from unittest.mock import patch
import unittest
import torch
from neuralsat.settings import DEFAULTS
from neuralsat.abstraction.bounding.optimization.optimizer import optimize
from neuralsat.abstraction.bounding.intervals.propagation import propagate
from .test_pipeline import fixture


class LearnedTests(unittest.TestCase):
    # Check that search-learned clauses use one optimizer pass without speculative root probing.
    def setUp(self):
        # Configure reproducible GPU relaxation with a short slope budget.
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required.')
        self.settings = replace(DEFAULTS, slope_iterations=20, branch_iterations=20,
                                optimize_intermediate=False, slope_dtype='float64')

    def test_root_does_not_probe(self):
        # Match the plain root bound while rejecting any attempted auxiliary mining call.
        _, graph, inputs, objectives = fixture()
        values = propagate(graph, inputs)
        plain = optimize(graph, values, objectives, settings=self.settings)
        with patch('neuralsat.abstraction.bounding.mining.policy.__mine', side_effect=AssertionError('root probing')):
            learned = optimize(graph, values, objectives, settings=replace(self.settings, hidden_mining='biccos'))
        torch.testing.assert_close(learned.lower, plain.lower, rtol=0, atol=0)
        self.assertEqual(learned.state.mining, {})

    def test_inherited_certificates_and_bounds(self):
        # Preserve learned clause metadata and whole-region validity during joint multiplier optimization.
        model, graph, inputs, objectives = fixture()
        values = propagate(graph, inputs)
        options = replace(self.settings, hidden_mining='certified', mining_singles=1, mining_pairs=0,
                          mining_value_candidates=0, mining_nonlinear_candidates=0,
                          mining_case_iterations=10, mining_keep_iterations=10, mining_refine_cases=0,
                          mining_rounds=1, mining_max_cuts=2)
        mined = optimize(graph, values, objectives, settings=options)
        for name, value in mined.state.beta.items():
            if name.startswith('__hidden_'):
                value.fill_(.25)
        original = mined.state.detached()
        with patch('neuralsat.abstraction.bounding.mining.policy.__mine', side_effect=AssertionError('probing')):
            result = optimize(graph, values, objectives, warm_state=mined.state,
                              settings=replace(self.settings, hidden_mining='biccos'))
        for field in ('slope', 'beta', 'mining'):
            for name, value in getattr(original, field).items():
                torch.testing.assert_close(getattr(mined.state, field)[name], value, rtol=0, atol=0)
        for name, value in mined.state.mining.items():
            torch.testing.assert_close(result.state.mining[name], value)
        grid = torch.cartesian_prod(torch.linspace(-1, 1, 21, device='cuda', dtype=torch.float64),
                                    torch.linspace(-1, 1, 21, device='cuda', dtype=torch.float64))
        for row in range(2):
            actual = model(grid*inputs['input'].upper[row])@objectives['2'][row].T
            self.assertTrue(bool((result.lower[row] <= actual.amin(0)+DEFAULTS.test_tolerance).all()))
