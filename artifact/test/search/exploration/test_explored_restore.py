from dataclasses import replace
from unittest.mock import patch
import unittest
import torch
from neuralsat.settings import DEFAULTS
from neuralsat.search.exploration.archive import Archive
from neuralsat.search.exploration.cover import restore
from neuralsat.search.bab import run
from .diverse_fixture import root, Task, Policy, split


class ExploredRestorationTests(unittest.TestCase):
    # Select explored complete alternative subtrees without confusing work volume with coverage.
    def setUp(self):
        # Create two competing root partitions whose bounds favor the second alternative.
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required.')
        self.settings = replace(DEFAULTS, exploration='diverse', exploration_restore='explored',
                                exploration_rounds=1, exploration_root_alternatives=2, exploration_batch_size=1)
        self.root = root()
        self.task = Task(self.root, self.settings)
        self.archive = Archive(self.root, self.settings, self.task)
        self.branches = split(Policy(), self.root, self.task, 2)
        self.archive.add(self.root, self.branches)
        self.branches.children.tensors['bound',] = torch.tensor([-2., -1., -2., -1.], device='cuda', dtype=torch.float64)
        self.archive.record(self.branches.children, self.task.empty_closed(), evaluated=True)

    def expand(self, rows, count=2):
        # Add complete alternative descendants beneath selected archived parents.
        parents = self.branches.children.select(torch.tensor(rows, device='cuda'))
        nested = split(Policy(), parents, self.task, count)
        self.archive.add(parents, nested)
        nested.children.tensors['bound',].fill_(-.5)
        return nested.children

    def test_explored_prefers_deeper_cover_despite_weaker_bound(self):
        # Count all alternatives beneath the first child while restoring only one complete covering pair.
        nested = self.expand([0])
        self.archive.record(nested, self.task.empty_closed(), evaluated=True)
        cover = restore(self.archive)
        selected = self.archive.storage.select(torch.tensor(cover.rows))
        self.assertEqual(selected.tensors['exploration_node',].tolist(), [5, 7, 3])
        self.assertEqual(cover.visited, 9)
        self.assertEqual(restore(self.archive, 1).visited, 5)
        self.assertEqual(cover.priority, 2.)
        lower, upper = selected.tensors['input_lower', 'x'], selected.tensors['input_upper', 'x']
        self.assertEqual(float((upper-lower).prod(1).sum()), 1.)

    def test_bound_strategy_preserves_previous_choice(self):
        # The existing default still restores the strongest worst bound instead of the most explored split.
        nested = self.expand([0])
        self.archive.record(nested, self.task.empty_closed(), evaluated=True)
        self.archive.storage.settings = replace(self.settings, exploration_restore='bound')
        cover = restore(self.archive)
        selected = self.archive.storage.select(torch.tensor(cover.rows))
        self.assertEqual(selected.tensors['exploration_node',].tolist(), [2, 4])
        self.assertEqual(cover.priority, 1.)
        self.assertEqual(cover.visited, 9)
        self.assertEqual(DEFAULTS.exploration_restore, 'bound')

    def test_incomplete_pairs_do_not_increase_explored_count(self):
        # A single evaluated child cannot boost a candidate whose sibling remains unexamined.
        nested = self.expand([1])
        self.archive.record(nested.select(torch.tensor([0], device='cuda')), self.task.empty_closed(), evaluated=True)
        cover = restore(self.archive)
        selected = self.archive.storage.select(torch.tensor(cover.rows))
        self.assertEqual(cover.visited, 5)
        self.assertEqual(selected.tensors['exploration_node',].tolist(), [1, 3])

    def test_completed_cover_beats_more_explored_pending_cover(self):
        # A proof of the whole root takes precedence over a larger partially explored alternative.
        nested = self.expand([0])
        self.archive.record(nested, self.task.empty_closed(), evaluated=True)
        complete = self.branches.children.select(torch.tensor([1, 3], device='cuda'))
        complete.tensors['bound',].fill_(.25)
        empty = complete.select(torch.empty(0, device='cuda', dtype=torch.long))
        self.archive.record(complete, complete.tensors['bound',].amin(), survivors=empty)
        cover = restore(self.archive)
        self.assertEqual(cover.rows, [])
        self.assertEqual(float(cover.closed), .25)
        self.assertEqual(cover.visited, 9)

    def test_each_ready_node_is_recomputed_once(self):
        # One restoration traversal visits each eligible archived node once even when many alternatives compete.
        nested = self.expand([0, 1])
        self.archive.record(nested, self.task.empty_closed(), evaluated=True)
        with patch.object(self.archive, 'closed_priority', wraps=self.archive.closed_priority) as measured:
            cover = restore(self.archive)
        self.assertEqual(cover.visited, 13)
        self.assertEqual(measured.call_count, 13)

    def test_timeout_keeps_every_original_root(self):
        # Incomplete exploration cannot drop the timed-out root or an untouched later objective.
        task = Task(root(2), self.settings)
        result = run(task, Policy(expire=True), self.settings, task.budget)
        self.assertEqual(result.reason, 'timeout')
        self.assertEqual(sorted(result.storage.values(('objective',)).tolist()), [0, 1])
        self.assertEqual(result.storage.values(('depth',)).tolist(), [0, 0])
