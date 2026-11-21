from dataclasses import replace
from unittest.mock import Mock
import unittest
import torch
from artifact.test.search import test_activation
from neuralsat.search.domains.storage import DomainStorage
from neuralsat.search.exploration.task import Frontier
from neuralsat.search.exploration.trees import explore


class RecordingEngine:
    # Close one root per exploratory tree and record every requested root partition.
    def __init__(self, task, settings):
        # Retain the original task to distinguish exploration from the final shared-engine call.
        self.task, self.settings, self.seen = task, settings, []

    def __call__(self, task, policy, settings, budget, splits, storage=None):
        # Return complete pending covers while simulating independent root proofs.
        if task is self.task:
            return storage
        identities = task.root.tensors['objective',]
        self.seen.append(identities.tolist())
        selected = (identities > len(self.seen)-1).nonzero().flatten()
        pending = DomainStorage(task.root.select(selected), self.settings)
        return Frontier(pending, 'exploration_limit', splits, False)


class ClosedRootTests(unittest.TestCase):
    # Avoid repeating certified root subproblems without discarding any unresolved root cover.
    def test_only_unresolved_roots_restart(self):
        # Keep the last unresolved root while earlier trees discharge two independent roots.
        fixture = test_activation.ActivationTests()
        fixture.setUp()
        root = fixture.task.root.select(torch.zeros(3, device='cuda', dtype=torch.long))
        root.tensors['objective',] = torch.arange(3, device='cuda')
        settings = replace(fixture.settings, exploration_trees=2, search_splits=None)
        task = Mock(root=root)
        task.priority.side_effect = torch.neg
        engine = RecordingEngine(task, settings)
        budget = Mock(expired=False)
        # Bypass numerical rebound to isolate complete-cover restoration.
        with unittest.mock.patch('neuralsat.search.exploration.trees.__rebound', side_effect=return_storage):
            result = explore(task, object(), settings, budget, 0, engine)
        self.assertEqual(engine.seen, [[0, 1, 2], [1, 2]])
        self.assertEqual(result.values(('objective',)).tolist(), [2])


def return_storage(task, original, storage, settings, budget):
    # Preserve the restored cover without performing numerical bounds in this scheduling test.
    return storage
