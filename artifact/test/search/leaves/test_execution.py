from dataclasses import replace
import unittest
import torch
import neuralsat as ns
from neuralsat.settings import DEFAULTS


class ExecutionTests(unittest.TestCase):
    # Exercise affine-leaf completion through public solver execution with optimization disabled.
    def test_joint_rows_close_without_branching(self):
        # Prove contradictory affine output rows jointly and report a nonnegative certified margin.
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required.')
        x = ns.Tensor('x', shape=(1, 2))
        network = ns.Network('identity', inputs={'input': (1, 2)}, outputs={'output': (1, 2)},
                             source=torch.nn.Sequential().cuda())
        scores = network(x)
        total = scores[0, 0]+scores[0, 1]
        settings = replace(DEFAULTS, slope_iterations=0, branch_iterations=0, search_splits=0)
        solver = ns.Solver(settings=settings)
        solver.add(ns.In(x, ns.Box(-1, 1)), total < 0, total >= 0)
        self.assertEqual(solver.check(), 'unsat')
        self.assertGreaterEqual(float(solver.lowerbound), 0)

    def test_lp_witness_preserves_conservative_margin(self):
        # Find a non-midpoint affine witness without reporting a false nonnegative margin for its SAT region.
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required.')
        x = ns.Tensor('x', shape=(1, 1))
        network = ns.Network('identity', inputs={'input': (1, 1)}, outputs={'output': (1, 1)},
                             source=torch.nn.Sequential().cuda())
        solver = ns.Solver(settings=replace(DEFAULTS, slope_iterations=0, search_splits=0))
        solver.add(ns.In(x, ns.Box(0, 1)), ns.All(network(x) > .75))
        self.assertEqual(solver.check(), 'sat')
        self.assertGreater(float(solver.model()['x']), .75)
        self.assertLess(float(solver.lowerbound), 0)
