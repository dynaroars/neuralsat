from dataclasses import replace
import unittest
import torch
import neuralsat as ns
from neuralsat.settings import DEFAULTS
from artifact.support.detector import TwoCandidateDetector


class MiningExecutionTests(unittest.TestCase):
    # Exercise the same mining-enabled abstraction through public GR and detector specifications.
    def setUp(self):
        # Require CUDA and bound auxiliary passes for application integration checks.
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required.')
        self.settings = replace(DEFAULTS, hidden_mining='certified', mining_singles=1, mining_pairs=0,
                                mining_case_iterations=3, mining_keep_iterations=3, mining_refine_cases=0,
                                mining_value_candidates=1, mining_nonlinear_candidates=1, mining_cover_depth=1,
                                mining_max_cuts=2, mining_rounds=1, slope_iterations=20, branch_iterations=3,
                                search_splits=2, sector_iterations=3, quadratic_iterations=3)

    def test_gr_target_and_unrestricted_search_use_certified_bounds(self):
        # Retain an explicit feasible GR margin while supporting finite and unrestricted optimization.
        model = torch.nn.Sequential(torch.nn.Linear(1, 2), torch.nn.ReLU(), torch.nn.Linear(2, 2)).double().cuda()
        with torch.no_grad():
            model[0].weight.copy_(torch.tensor([[1.], [-1.]], device='cuda'))
            model[0].bias.zero_()
            model[2].weight.copy_(torch.tensor([[1., -1.], [0., 0.]], device='cuda'))
            model[2].bias.zero_()
        network = ns.Network('classifier', inputs={'x': (1, 1)}, outputs={'scores': (1, 2)}, source=model)
        x, y = ns.Tensor('x', shape=(1, 1)), ns.Tensor('y', shape=(1, 1))
        quantity = ns.GlobalRobustness(network(x), network(y), source=0, destination=1)
        solver = ns.Solver(timeout=30, settings=self.settings)
        solver.add(ns.In(x, ns.Box(-1, 1)), ns.In(y, ns.Box(-1, 1)), ns.All(ns.Abs(x-y) <= 0.25))
        optimized = solver.optimize(quantity)
        self.assertGreaterEqual(optimized.upperbound.item(), 0.25-1e-8)
        self.assertLess(optimized.upperbound.item(), 1.)
        target = solver.optimize(quantity, target=1.)
        self.assertEqual(target.reason, 'target')

    def test_detector_winner_constraints_execute_with_mining_enabled(self):
        # Preserve detector winner disjunctions and decoder-margin semantics with shared mining enabled.
        model = TwoCandidateDetector().double().cuda().eval().requires_grad_(False)
        detector = ns.Network('detector', inputs={'x': (1, 1)},
                              outputs={'offsets': (1, 2, 4), 'scores': (1, 2)}, source=model)
        x = ns.Tensor('x', shape=(1, 1))
        offsets, scores = detector(x)
        wins = ns.All(scores[0, :, None]-scores[0, None, :] >= 0, axis=-1)
        margin = ns.DecoderIoUMargin(offsets[0], anchors=[[0, 0, 2, 2], [0, 0, 2, 2]],
                                    reference_box=[-1, -1, 1, 1], threshold=.5)
        for upper, expected in ((.4, 'unsat'), (1., 'sat')):
            solver = ns.Solver(timeout=30, settings=self.settings)
            solver.add(ns.In(x, ns.Box(0, upper)), ns.Any(ns.And(wins, margin < 0)))
            self.assertEqual(solver.check(), expected)
