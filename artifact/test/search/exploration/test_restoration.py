from dataclasses import replace
from unittest.mock import Mock
import unittest
import torch
from neuralsat.search.exploration.trees import __rebound as rebound, __restore as restore
from neuralsat.search.domains.storage import DomainStorage
from artifact.test.search import test_activation


def unchanged(batch):
    # Preserve every supplied region when testing restoration independently of pruning.
    return batch


def prune_terminal(batch):
    # Model verification pruning that may only consume freshly evaluated proof flags.
    return batch.select((~batch.tensors['terminal',]).nonzero().flatten())


class RestorationTests(unittest.TestCase):
    # Check complete-cover selection and bounded GPU restoration independently of branch heuristics.
    def setUp(self):
        # Build a real cached root batch and simple task callbacks on the configured GPU.
        fixture = test_activation.ActivationTests()
        fixture.setUp()
        self.root = fixture.task.root
        self.settings = replace(fixture.settings, search_batch_size=3)
        self.task = Mock()
        self.task.prune.side_effect = unchanged
        self.task.priority.side_effect = torch.neg

    def test_chunked_restore_and_timeout(self):
        # Never transfer a whole restored frontier for bounding and preserve all leaves after expiry.
        batch = self.root.select(torch.zeros(17, device='cuda', dtype=torch.long))
        storage = DomainStorage(batch, self.settings)
        for expired in (False, True):
            self.task.evaluate.reset_mock()
            result = rebound(self.task, self.root, storage, self.settings, Mock(expired=expired))
            self.assertEqual(len(result), 17)
            calls = self.task.evaluate.call_args_list
            self.assertEqual(len(calls), 0 if expired else 6)
            self.assertTrue(all(len(call.args[0]) <= self.settings.search_batch_size for call in calls))
            torch.testing.assert_close(result.values(('bound',)), storage.values(('bound',)))

    def test_whole_frontier_per_root(self):
        # Select all leaves from one tree for each root instead of choosing incompatible individual leaves.
        original = self.root.select(torch.zeros(2, device='cuda', dtype=torch.long))
        original.tensors['objective',] = torch.tensor([0, 1], device='cuda')
        first = original.select(torch.tensor([0, 0, 1, 1, 1, 1], device='cuda'))
        second = original.select(torch.tensor([0, 0, 0, 1, 1], device='cuda'))
        first.tensors['bound',] = torch.arange(6, device='cuda', dtype=torch.float64)[:, None].expand(-1, 2)
        second.tensors['bound',] = torch.arange(10, 15, device='cuda', dtype=torch.float64)[:, None].expand(-1, 2)
        restored = restore(self.task, original, [DomainStorage(first, self.settings), DomainStorage(second, self.settings)], self.settings)
        self.assertEqual(len(restored), 4)
        torch.testing.assert_close(restored.values(('bound',))[:, 0], torch.tensor([0., 1., 13., 14.], dtype=torch.float64))

    def test_expired_blocked_leaves_survive(self):
        # Preserve unresolved unbranchable leaves when timeout prevents recomputing their proof flags.
        batch = self.root.select(torch.zeros(5, device='cuda', dtype=torch.long))
        batch.tensors['terminal',].fill_(True)
        storage = DomainStorage(batch, self.settings)
        self.task.prune.side_effect = prune_terminal
        result = rebound(self.task, self.root, storage, self.settings, Mock(expired=True))
        self.assertEqual(len(result), 5)
        self.task.evaluate.assert_not_called()
        self.task.prune.assert_not_called()
