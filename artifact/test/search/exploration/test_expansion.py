from dataclasses import replace
from time import monotonic
import unittest
import torch
from neuralsat.search.exploration.expansion import BatchExpansion
from neuralsat.search.policies.width import Width
from neuralsat.search.bab import run
from artifact.test.search import test_activation


class ExpiringWidth(Width):
    # Expire the real budget after generating a partition but before its frontier can be committed.
    def split(self, batch, task=None):
        # Build a normal complete partition and then interrupt the enclosing engine.
        result = super().split(batch, task)
        task.budget.deadline = monotonic()
        return result


class ExpansionTests(unittest.TestCase):
    # Validate nested split accounting and retention of leaves that cannot be partitioned further.
    def setUp(self):
        # Allocate a cached GPU root and the real optimization task protocol.
        fixture = test_activation.ActivationTests()
        fixture.setUp()
        self.task, self.root = fixture.task, fixture.task.root
        self.task.remaining_splits = None
        self.policy = BatchExpansion(Width(), 200)

    def test_budget_counts_internal_nodes(self):
        # Fill only four leaves when the complete expansion may commit three internal splits.
        self.task.remaining_splits = 3
        result = self.policy.split(self.root, self.task)
        self.assertEqual(result.count, 3)
        self.assertEqual(len(result.children), 4)
        self.assertTrue(bool(result.branched.all()))

    def test_unbranchable_nested_leaves_survive(self):
        # Retain adjacent-float intervals without marking unresolved leaves as proven terminal domains.
        lower = self.root.tensors['input_lower', 'input']
        upper = self.root.tensors['input_upper', 'input']
        lower.fill_(1.)
        upper.fill_(1.)
        upper[:, 0] += 2*torch.finfo(upper.dtype).eps
        result = self.policy.split(self.root, self.task)
        self.assertEqual(result.count, 1)
        self.assertEqual(len(result.children), 2)
        self.assertFalse(bool(result.children.tensors['terminal',].any()))
        self.assertEqual(result.children.tensors['input_lower', 'input'][:, 0].min().item(), 1.)
        self.assertEqual(result.children.tensors['input_upper', 'input'][:, 0].max().item(), upper[0, 0].item())

    def test_timeout_does_not_commit_partial_expansion(self):
        # Return the original covering bound with zero committed splits when a probe exhausts the budget.
        settings = replace(self.task.settings, exploration='multi_tree', search_splits=10)
        self.task.settings = settings
        result = run(self.task, ExpiringWidth(), settings, self.task.budget)
        self.assertEqual(result.splits, 0)
        self.assertEqual(result.reason, 'timeout')
        torch.testing.assert_close(result.upperbound, self.root.tensors['bound',])
