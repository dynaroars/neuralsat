from dataclasses import replace
import unittest
import torch
import neuralsat as ns
from neuralsat.settings import DEFAULTS


class ReviewExecutionTests(unittest.TestCase):
    # Exercise public execution on the review's counterexamples and Boolean feasibility semantics.
    def setUp(self):
        # Allocate modest GPU budgets for public regression checks.
        self.settings = replace(DEFAULTS, intermediate_iterations=5, slope_iterations=30,
                                branch_iterations=5, search_splits=16, sector_iterations=5, quadratic_iterations=5)

    def test_prelu_gr_preserves_feasible_margin(self):
        # Reject upper bounds below explicit feasible witnesses for both PReLU slope regimes.
        for slope in (.5, 2.):
            model = torch.nn.Sequential(torch.nn.PReLU(1, slope), torch.nn.Linear(1, 2)).double().cuda()
            with torch.no_grad():
                model[1].weight.copy_(torch.tensor([[1.], [0.]], device='cuda'))
                model[1].bias.copy_(torch.tensor([2*slope, 0.], device='cuda'))
            model.requires_grad_(False)
            net = ns.Network('prelu', inputs={'x': (1, 1)}, outputs={'scores': (1, 2)}, source=model)
            x, y = ns.Tensor('x', shape=(1, 1)), ns.Tensor('y', shape=(1, 1))
            quantity = ns.GlobalRobustness(net(x), net(y), source=0, destination=1)
            for relational in (False, True):
                solver = ns.Solver(timeout=20, settings=replace(self.settings, relational_bounds=relational, search_splits=0))
                solver.add(ns.In(x, ns.Box(-3, -1)), ns.In(y, ns.Box(-3, -1)), ns.All(ns.Abs(x-y) <= .5))
                self.assertGreaterEqual(solver.optimize(quantity).upperbound.item(), slope/2-DEFAULTS.test_tolerance)
            solver.add(ns.All(x >= 2))
            self.assertEqual(solver.optimize(quantity).upperbound.item(), 0)

    def test_check_strictness_disjunction_and_incremental_witness(self):
        # Preserve strict boundaries and invalidate witnesses when assertions change.
        x = ns.Tensor('x', shape=(1,))
        solver = ns.Solver(timeout=20, settings=self.settings)
        solver.add(ns.In(x, ns.Box(-1, 1)), ns.Any((x < -.5) | (x > .5)))
        self.assertEqual(solver.check(), 'sat')
        self.assertGreater(abs(solver.model()['x'].item()), .5)
        solver.push()
        solver.add(ns.All(x == 0))
        with self.assertRaises(RuntimeError):
            solver.model()
        self.assertEqual(solver.check(), 'unsat')
        solver.pop()
        self.assertEqual(solver.check(), 'sat')
        impossible = ns.Solver(timeout=20, settings=self.settings)
        impossible.add(ns.In(x, ns.Box(-1, 1)), ns.All(x*x < 0))
        self.assertEqual(impossible.check(), 'unsat')

    def test_nonrepresentable_specification_boundary(self):
        # Avoid accepting a rounded point that lies outside an exact decimal constraint.
        x = ns.Tensor('x', shape=())
        solver = ns.Solver(timeout=10, settings=self.settings)
        solver.add(x >= ns.Literal('0.1'), x <= ns.Literal('0.1'))
        self.assertEqual(solver.check(), 'unknown')

    def test_lazy_large_disjunction(self):
        # Stop on the first satisfying case without compiling every disjunct.
        x = ns.Tensor('x', shape=())
        solver = ns.Solver(timeout=10, settings=self.settings)
        solver.add(x >= 0, x <= 1, ns.Or(x >= 0, *(x > index for index in range(1, 10001))))
        self.assertEqual(solver.check(), 'sat')

    def test_od_constraints_reach_public_verification(self):
        # Prove the restricted decoder region and return a concrete violation in the larger region.
        offsets = ns.Tensor('offsets', shape=(1, 4))
        margin = ns.DecoderIoUMargin(offsets, anchors=[[0, 0, 2, 2]],
                                    reference_box=[-1, -1, 1, 1], threshold=.5)
        solver = ns.Solver(timeout=30, settings=replace(self.settings, intermediate_iterations=100, slope_iterations=100))
        solver.add(ns.In(offsets, ns.Box([[0, 0, 0, 0]], [[.75, 0, 0, 0]])), ns.Any(margin < 0))
        solver.push()
        solver.add(offsets[0, 0] <= .1)
        self.assertEqual(solver.check(), 'unsat')
        self.assertGreater(solver.lowerbound.item(), 1.)
        self.assertLessEqual(solver.lowerbound.item(), 1.4+DEFAULTS.test_tolerance)
        solver.pop()
        self.assertEqual(solver.check(), 'sat')
        dx = solver.model()['offsets'][0, 0].item()
        self.assertLess(2-6*dx, 0)

    def test_nested_boolean_reductions_and_negations(self):
        # Preserve axis reductions and De Morgan semantics when streaming verification cases.
        x = ns.Tensor('x', shape=(2, 2))
        value = [[-1., 1.], [-2., 2.]]
        formulas = ((ns.All(ns.Any(x > 0, axis=1)), 'sat'),
                    (ns.Not(ns.Any(x > 0)), 'unsat'),
                    (ns.All((x < 0) | (x > 0)), 'sat'),
                    (ns.Not(ns.All(x < 3)), 'unsat'))
        for formula, expected in formulas:
            solver = ns.Solver(timeout=10, settings=self.settings)
            solver.add(ns.In(x, ns.Box(value, value)), formula)
            self.assertEqual(solver.check(), expected)

    def test_detector_winner_disjunction_through_network_ports(self):
        # Verify both winner regions and validate one tied-winner violation through the public API.
        from artifact.support.detector import TwoCandidateDetector
        model = TwoCandidateDetector().double().cuda().eval().requires_grad_(False)
        detector = ns.Network('detector', inputs={'x': (1, 1)},
                              outputs={'offsets': (1, 2, 4), 'scores': (1, 2)}, source=model)
        x = ns.Tensor('x', shape=(1, 1))
        offsets, scores = detector(x)
        wins = ns.All(scores[0, :, None]-scores[0, None, :] >= 0, axis=-1)
        margin = ns.DecoderIoUMargin(offsets[0], anchors=[[0, 0, 2, 2], [0, 0, 2, 2]],
                                    reference_box=[-1, -1, 1, 1], threshold=.5)
        for upper, expected in ((.4, 'unsat'), (1., 'sat')):
            solver = ns.Solver(timeout=20, settings=self.settings)
            solver.add(ns.In(x, ns.Box(0, upper)), ns.Any(ns.And(wins, margin < 0)))
            self.assertEqual(solver.check(), expected)
            if expected == 'sat':
                predicted_offsets, predicted_scores = model(solver.model()['x'])
                self.assertGreaterEqual(predicted_scores[0, 1].item(), predicted_scores[0, 0].item())
                self.assertLess(2-6*predicted_offsets[0, 1, 0].item(), 0)

    def test_tensor_disjunction_reaches_later_elements(self):
        # Preserve distinct tensor elements when the first disjunct fails and a later one succeeds.
        x = ns.Tensor('x', shape=(2,))
        solver = ns.Solver(timeout=10, settings=self.settings)
        solver.add(ns.In(x, ns.Box([-1, 1], [-1, 1])), ns.Any(x > 0))
        self.assertEqual(solver.check(), 'sat')
