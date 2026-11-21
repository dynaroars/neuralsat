from dataclasses import replace
import unittest
import torch
from neuralsat.settings import DEFAULTS
from neuralsat.solver.witnesses.failed import FailedMidpoints
from .fixture import root, Problem


class FailedMidpointTests(unittest.TestCase):
    # Cache rejected original midpoints without suppressing changed domains or valid counterexamples.
    def setUp(self):
        # Exercise bitwise root matching and candidate selection on the solver's GPU device.
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required.')
        self.root, self.problem = root(), Problem()
        self.search = FailedMidpoints(self.problem, self.root, DEFAULTS)

    def test_duplicate_roots_checked_once_then_skipped(self):
        # Repeated activation descendants share one failed midpoint check per original root.
        batch = self.root.select(torch.tensor([1, 0, 1, 0], device='cuda'))
        self.assertIsNone(self.search.search(batch))
        self.assertEqual(self.problem.calls, [[0, 1]])
        self.assertIsNone(self.search.search(batch))
        self.assertEqual(len(self.problem.calls), 1)

    def test_changed_box_still_finds_valid_counterexample(self):
        # An input split with a new midpoint reaches the original validator after the root midpoint failed.
        self.assertIsNone(self.search.search(self.root))
        batch = self.root.select(torch.tensor([0, 1], device='cuda'))
        batch.tensors['input_lower', 'x'][0].fill_(.8)
        assignment = self.search.search(batch)
        self.assertTrue((assignment['x'] > .75).all())
        self.assertEqual(self.problem.calls[-1], [0])
        self.assertIsNotNone(self.search.search(batch))
        self.assertEqual(len(self.problem.calls), 3)

    def test_success_does_not_mark_roots_failed(self):
        # A successful candidate is never stored as a rejected original midpoint.
        self.root.tensors['input_lower', 'x'].fill_(.8)
        search = FailedMidpoints(self.problem, self.root, DEFAULTS)
        self.assertIsNotNone(search.search(self.root))
        self.assertFalse(search.failed.any())
        self.assertIsNotNone(search.search(self.root))
        self.assertEqual(len(self.problem.calls), 2)

    def test_case_changes_are_not_reused(self):
        # Identical numeric boxes from changed specification identities require their own validation.
        self.search.search(self.root)
        batch = self.root.select(torch.tensor([0, 1], device='cuda'))
        batch.tensors['cache', 'case_id'][0] = 7
        self.search.search(batch)
        self.assertEqual(self.problem.calls[-1], [0])
        del batch.tensors['cache', 'case_id']
        self.search.search(batch)
        self.assertEqual(self.problem.calls[-1], [0, 1])

    def test_all_input_endpoints_participate(self):
        # Changing a secondary input or a signed zero invalidates an otherwise identical cached root.
        self.search.search(self.root)
        batch = self.root.select(torch.tensor([0, 1], device='cuda'))
        batch.tensors['input_upper', 'y'][0] = .9
        batch.tensors['input_lower', 'x'][1, 0] = -0.
        self.search.search(batch)
        self.assertEqual(self.problem.calls[-1], [0, 1])

    def test_invalid_endpoints_are_not_hidden_by_cache(self):
        # Previously failed roots still reject malformed endpoint ranges before skipping any work.
        self.search.search(self.root)
        for value in (torch.nan, torch.inf, 2.):
            batch = self.root.select(torch.tensor([0], device='cuda'))
            batch.tensors['input_lower', 'x'][0, 0] = value
            with self.assertRaises(ValueError):
                self.search.search(batch)

    def test_capacity_limit_preserves_uncached_behavior(self):
        # Roots outside the byte budget continue through the unmodified witness validator on every call.
        settings = replace(DEFAULTS, witness_cache_bytes=105)
        search = FailedMidpoints(self.problem, self.root, settings)
        self.assertEqual(search.roots.count, 1)
        search.search(self.root)
        search.search(self.root)
        self.assertEqual(self.problem.calls, [[0, 1], [1]])
        disabled = FailedMidpoints(self.problem, self.root, replace(DEFAULTS, witness_cache_bytes=0))
        disabled.search(self.root)
        self.assertEqual(self.problem.calls[-1], [0, 1])

    def test_snapshot_survives_source_mutation(self):
        # Mutating an incoming root tensor cannot mutate the saved failed-midpoint identity.
        self.search.search(self.root)
        self.root.tensors['input_upper', 'y'][0] = .9
        self.search.search(self.root)
        self.assertEqual(self.problem.calls[-1], [0])

    def test_empty_roots_and_candidates_need_no_validation(self):
        # Empty initialization or candidate subsets must not index nonexistent input rows.
        empty = self.root.select(torch.empty(0, device='cuda', dtype=torch.long))
        for capacity in (0, DEFAULTS.witness_cache_bytes):
            search = FailedMidpoints(self.problem, empty, replace(DEFAULTS, witness_cache_bytes=capacity))
            self.assertIsNone(search.search(empty))
        self.assertIsNone(self.search.search(empty))
        self.assertEqual(self.problem.calls, [])
