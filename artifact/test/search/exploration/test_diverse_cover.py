from dataclasses import replace
import unittest
import torch
from neuralsat.settings import DEFAULTS
from neuralsat.search.exploration.archive import Archive
from neuralsat.search.exploration.cover import restore
from .diverse_fixture import root, Task, Policy, split


class DiverseCoverTests(unittest.TestCase):
    # Require complete sibling coverage when restoring a subset of alternative search work.
    def setUp(self):
        # Keep test domains on the same GPU path as real cached search states.
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required.')
        self.settings = replace(DEFAULTS, exploration='diverse', domain_pin_memory=False)
        self.root = root()
        self.task = Task(self.root, self.settings)
        self.archive = Archive(self.root, self.settings, self.task)
        self.alternatives = split(Policy(), self.root, self.task, 2)
        self.archive.add(self.root, self.alternatives)

    def test_partial_pair_uses_original_parent(self):
        # A strong single child cannot replace its unexamined sibling or the original root.
        child = self.alternatives.children.select(torch.tensor([0], device='cuda'))
        child.tensors['bound',].fill_(-1)
        self.archive.record(child, self.task.empty_closed(), evaluated=True)
        cover = restore(self.archive)
        self.assertEqual(cover.rows, [0])

    def test_alternative_siblings_are_never_mixed(self):
        # Choose the best whole pair rather than combining the strongest children of different splits.
        children = self.alternatives.children
        children.tensors['bound',] = torch.tensor([-.1, -.8, -.9, -.2], device='cuda', dtype=torch.float64)
        self.archive.record(children, self.task.empty_closed(), evaluated=True)
        cover = restore(self.archive)
        restored = self.archive.storage.select(torch.tensor(cover.rows))
        self.assertEqual(restored.tensors['exploration_node',].tolist(), [2, 4])
        lower, upper = restored.tensors['input_lower', 'x'], restored.tensors['input_upper', 'x']
        torch.testing.assert_close((upper-lower).prod(1).sum(), lower.new_tensor(1.))

    def test_verified_and_pending_siblings_keep_closed_bound(self):
        # A selected pair retains its proven sibling's contribution while carrying the pending sibling forward.
        children = self.alternatives.children
        children.tensors['bound',].fill_(-1)
        children.tensors['bound',][0] = .25
        self.archive.record(children, self.task.empty_closed(), evaluated=True)
        proven = children.select(torch.tensor([0], device='cuda'))
        empty = proven.select(torch.empty(0, device='cuda', dtype=torch.long))
        self.archive.record(proven, proven.tensors['bound',].amin(), survivors=empty)
        cover = restore(self.archive)
        self.assertEqual(len(cover.rows), 1)
        self.assertEqual(float(cover.closed), .25)
        remaining = self.archive.storage.select(torch.tensor(cover.rows))
        self.assertEqual(remaining.tensors['exploration_node',].tolist(), [3])

    def test_nested_pair_restores_recursively(self):
        # Replace one sibling with its complete descendants without dropping the other original sibling.
        children = self.alternatives.children
        children.tensors['bound',].fill_(-2)
        self.archive.record(children, self.task.empty_closed(), evaluated=True)
        parent = children.select(torch.tensor([0], device='cuda'))
        nested = split(Policy(), parent, self.task, 1)
        self.archive.add(parent, nested)
        nested.children.tensors['bound',].fill_(.5)
        empty = nested.children.select(torch.empty(0, device='cuda', dtype=torch.long))
        self.archive.record(nested.children, nested.children.tensors['bound',].amin(), survivors=empty)
        cover = restore(self.archive)
        self.assertEqual(len(cover.rows), 1)
        self.assertEqual(float(cover.closed), .5)
