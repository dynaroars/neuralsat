import unittest

import torch
from artifact.support.gr import GlobalRobustnessCase


class GlobalRobustnessThresholdTests(unittest.TestCase):
    # Group regression checks for global robustness threshold behavior.
    def test_no_target_retains_best_upper_bound(self):
        # Check no target retains best upper bound.
        case = GlobalRobustnessCase()
        result = case.optimize()
        history = torch.stack(tuple(-value for value in result.history))
        upper = -result.result.lower
        exact = case.exact_upper()
        torch.testing.assert_close(exact, case.tensor([[0.5]]))
        torch.testing.assert_close(case.witness(0.25, 0.), exact.squeeze())
        self.assertTrue((history >= exact).all())
        self.assertTrue((history[1:] <= history[:-1]).all())
        torch.testing.assert_close(upper, history[-1])
        self.assertLess(upper.item(), 0.55)
        self.assertFalse((history < -float('inf')).any())

    def test_finite_target_is_excluded_by_optimized_bound(self):
        # Check finite target is excluded by optimized bound.
        case = GlobalRobustnessCase(1.)
        result = case.optimize()
        upper = -result.result.lower
        history = torch.stack(tuple(-value for value in result.history))
        crossings = (history[:, 0, 0] < 1.).nonzero().flatten()
        self.assertGreater(len(crossings), 0)
        self.assertLess(crossings[0].item(), len(history) - 1)
        self.assertLess(upper.item(), 1.)
        normalized_lower = case.violation_lower(result.state)
        torch.testing.assert_close(normalized_lower, 1. - upper)
        self.assertGreater(normalized_lower.item(), 0.)

    def test_lower_target_has_a_valid_violating_pair(self):
        # Check lower target has a valid violating pair.
        case = GlobalRobustnessCase(0.25)
        upper = case.exact_upper()
        margin = case.witness(0.21875, -0.03125)
        self.assertGreater(margin.item(), 0.25)
        self.assertLessEqual(margin.item(), upper.item())
        self.assertLess(case.violation_lower(case.exact_state()).item(), 0.)

    def test_nonstrict_violation_includes_threshold_equality(self):
        # Check nonstrict violation includes threshold equality.
        case = GlobalRobustnessCase(0.5)
        self.assertEqual(case.violation.operator, '>=')
        self.assertEqual(case.violation_lower(case.exact_state()).item(), 0.)
        self.assertEqual(case.witness(0.25, 0.).item(), 0.5)

    def test_strict_violation_excludes_threshold_equality(self):
        # Check strict violation excludes threshold equality.
        case = GlobalRobustnessCase(0.5, strict=True)
        self.assertEqual(case.violation.operator, '>')
        self.assertEqual(case.violation_lower(case.exact_state()).item(), 0.)
        self.assertEqual(case.exact_upper().item(), 0.5)
