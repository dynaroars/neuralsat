from dataclasses import replace
import unittest
import torch
import neuralsat as ns
from neuralsat.settings import DEFAULTS
from artifact.test.abstraction.bounding.mining import test_execution as mining_tests


class ClippingExecutionTests(mining_tests.MiningExecutionTests):
    # Exercise GR and OD through complete clipping combined with inherited mining constraints.
    def setUp(self):
        # Enable complete input and intermediate clipping for the public application checks.
        super().setUp()
        self.settings = replace(self.settings, clipping='complete', clipping_intermediate=True,
                                clipping_outputs=True, clipping_chunk_size=2)


class ClippingCoverTests(unittest.TestCase):
    # Preserve whole-domain margins when clipping removes already verified regions.
    def setUp(self):
        # Require GPU execution for public solver tests with exact scalar affine networks.
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required.')
        self.settings = replace(DEFAULTS, clipping='complete', clipping_outputs=True,
                                slope_iterations=5, search_splits=4)
        model = torch.nn.Sequential(torch.nn.Linear(1, 1)).double().cuda()
        with torch.no_grad():
            model[0].weight.fill_(1.)
            model[0].bias.zero_()
        self.network = ns.Network('identity', inputs={'x': (1, 1)}, outputs={'y': (1, 1)}, source=model)
        self.x = ns.Tensor('x', shape=(1, 1))

    def test_output_clipping_preserves_closed_region_margin(self):
        # Prove incompatible output predicates without claiming an unbounded full-domain margin.
        solver = ns.Solver(settings=self.settings)
        y = self.network(self.x)[0, 0]
        solver.add(ns.In(self.x, ns.Box(-1., 1.)), y <= -0.5, y >= 0.5)
        self.assertEqual(solver.check(), 'unsat')
        self.assertTrue(torch.isfinite(solver.lowerbound).all())
        self.assertGreaterEqual(solver.lowerbound.item(), 0.)
        self.assertLessEqual(solver.lowerbound.item(), 0.5+1e-8)

    def test_equal_boundary_remains_satisfiable(self):
        # Retain a zero-width feasible boundary rather than treating touching intervals as empty.
        solver = ns.Solver(settings=self.settings)
        solver.add(ns.In(self.x, ns.Box(-1., 1.)), self.network(self.x)[0, 0] == 1.)
        self.assertEqual(solver.check(), 'sat')

    def test_or_cases_do_not_intersect_their_halfspaces(self):
        # Keep independent alternative output constraints separate while searching for one witness.
        solver = ns.Solver(settings=self.settings)
        y = self.network(self.x)[0, 0]
        solver.add(ns.In(self.x, ns.Box(-1., 1.)), ns.Or(y <= -0.9, y >= 0.9))
        self.assertEqual(solver.check(), 'sat')
