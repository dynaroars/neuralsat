from dataclasses import replace
import unittest
import torch
from neuralsat.settings import DEFAULTS
from neuralsat.abstraction.bounding.mining.admission import Admission
from neuralsat.abstraction.bounding.mining.pool import ConflictPool
from neuralsat.abstraction.representation.state.cache import BoundCache
from neuralsat.search.domains.batch import DomainBatch
from neuralsat.search.domains.storage import DomainStorage
from artifact.test.abstraction.bounding.mining.test_pipeline import fixture


class SlotGenerationTests(unittest.TestCase):
    # Preserve untouched learned multipliers while resetting changed slots across queued roots.
    def test_replacement_append_and_reordered_queue(self):
        # Reset only replaced, new, or inactive slots while retaining the scalar queued generation.
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required.')
        _, graph, inputs, _ = fixture()
        settings = replace(DEFAULTS, hidden_mining='biccos', conflict_max_cuts=3)
        pool = ConflictPool(graph, inputs, settings)
        objective = ('verification',)
        for root in (0, 1):
            entries = pool.records.setdefault((root, objective), [])
            admission = Admission(entries, 3)
            pool.admissions[root, objective] = admission
            admission.add(((1, 0, 1), (1, 1, 1)), torch.tensor([1., 1.]))
            admission.add(((1, 2, 1),), torch.tensor([2., 2.]))
        cache = BoundCache({('certified', objective): torch.ones(2, 2, device='cuda')})
        batch = DomainBatch.root(inputs, torch.zeros(2, device='cuda'), cache, settings)
        pool.apply(batch, cache)
        beta_key = ('beta', objective, '__hidden_indicator@search')
        cache.tensors[beta_key] = torch.full((2, 2, 3), .7, device='cuda')
        batch.retain(cache)
        pool.release(batch)
        pool.admissions[0, objective].add(((1, 0, 1),), torch.tensor([1., 1.]))
        pool.banks.pop(objective)
        selected = batch.select(torch.tensor([1, 0, 1], device='cuda'))
        refreshed = selected.cache
        pool.apply(selected, refreshed)
        expected = torch.tensor([[[.7, .7, 0.]], [[0., .7, 0.]], [[.7, .7, 0.]]], device='cuda').expand(3, 2, 3)
        torch.testing.assert_close(refreshed.tensors[beta_key], expected)
        selected.retain(refreshed)
        pool.release(selected)
        storage = DomainStorage(selected, settings)
        queued = storage.select(torch.tensor([1, 0]))
        generation = ('cache', 'mining', objective, 'search_generation')
        self.assertEqual(queued.tensors[generation].shape, (2, 1))
        self.assertEqual(queued.tensors[generation].flatten().tolist(), [3, 2])
        pool.admissions[0, objective].add(((1, 1, -1),), torch.tensor([1., 1.]))
        pool.banks.pop(objective)
        cache = queued.cache
        cache.tensors[beta_key][:, :, 2] = .9
        pool.apply(queued, cache)
        torch.testing.assert_close(cache.tensors[beta_key][:, :, 2], torch.zeros(2, 2, device='cuda'))
        torch.testing.assert_close(cache.tensors[beta_key][:, :, 1], torch.full((2, 2), .7, device='cuda'))
