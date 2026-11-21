from dataclasses import replace
from unittest.mock import patch
import unittest
import torch
import neuralsat as ns
from neuralsat.settings import DEFAULTS
from neuralsat.abstraction.operators.batch import BatchLift
from neuralsat.abstraction.operators.activation.relu import ReLU
from neuralsat.abstraction.bounding.intervals.bounds import Bounds
from neuralsat.abstraction.bounding.mining.candidates import phase_parent
from neuralsat.abstraction.bounding.mining.pool import ConflictPool
from neuralsat.abstraction.constraints.hidden.indicator import propagate
from neuralsat.abstraction.constraints.hidden.sparse import HiddenCuts
from .test_pipeline import fixture


class PublicPhaseTests(unittest.TestCase):
    # Require phase learning and indicator propagation to work through public model-batch wrappers.
    def setUp(self):
        # Allocate reproducible verification and model batches on GPU.
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required.')
        torch.manual_seed(DEFAULTS.test_seed)
        self.options = {'device': 'cuda', 'dtype': torch.float64}

    def test_lifted_phase_planes(self):
        # Enclose sampled activation values and phase indicators without mixing model or verifier batches.
        operator = BatchLift(ReLU())
        self.assertEqual(phase_parent(BatchLift(operator), ('x',)), 'x')
        lower = torch.randn(2, 3, 4, **self.options)-1
        upper = lower+2
        bounds = (Bounds(lower, upper),)
        wedge = torch.randn(2, 5, 3, 4, **self.options)
        coefficient = torch.randn_like(wedge)
        slope = operator.initialize_slope(bounds, 5)
        parents, bias = propagate(operator, wedge, bounds, slope, coefficient)
        self.assertEqual(parents[0].shape, wedge.shape)
        self.assertEqual(bias.shape, (2, 5))
        for _ in range(30):
            point = lower+torch.rand_like(lower)*(upper-lower)
            actual = (wedge*point[:, None].relu()+coefficient*(point[:, None] >= 0)).flatten(2).sum(-1)
            plane = (parents[0]*point[:, None]).flatten(2).sum(-1)+bias
            self.assertTrue(bool((actual >= plane-DEFAULTS.test_tolerance).all()))

    def test_public_model_learns_and_applies_clauses(self):
        # Verify a concrete class inequality while requiring learned clauses to reach the public bound path.
        model, _, _, _ = fixture()
        model.requires_grad_(False)
        settings = replace(DEFAULTS, hidden_mining='biccos', slope_iterations=15, branch_iterations=10,
                           optimize_intermediate=False, search_batch_size=8)
        for size in (1, 2):
            with self.subTest(model_batch=size):
                network = ns.Network('phase_model', inputs={'input': (size, 2)}, outputs={'scores': (size, 2)}, source=model)
                x = ns.Tensor('x', shape=(size, 2))
                scores = network(x)
                solver = ns.Solver(timeout=20, settings=settings)
                solver.add(ns.In(x, ns.Box(-.5, .5)), ns.Any(scores[:, 0] >= scores[:, 1]+.01))
                with patch.object(ConflictPool, 'observe', autospec=True, side_effect=ConflictPool.observe) as observed:
                    with patch.object(HiddenCuts, 'terms', autospec=True, side_effect=HiddenCuts.terms) as applied:
                        self.assertEqual(solver.check(), 'unsat')
                self.assertTrue(any(call.args[0].records for call in observed.call_args_list))
                self.assertGreater(applied.call_count, 0)

    def test_projection_preserves_model_batch(self):
        # Project lifted slopes safely even when merging produces overlapping views of the original storage.
        operator = BatchLift(ReLU())
        for size in (1, 2):
            bounds = (Bounds(torch.full((2, size, 3), -1., **self.options), torch.ones(2, size, 3, **self.options)),)
            for rows in (1, 3):
                slope = operator.initialize_slope(bounds, rows).uniform_(-1, 2)
                expected = slope.clamp(0, 1)
                operator.project_slope(slope)
                torch.testing.assert_close(slope, expected)
