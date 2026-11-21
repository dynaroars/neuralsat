import unittest
from dataclasses import replace
import torch
from neuralsat.settings import DEFAULTS
from neuralsat.abstraction.bounding.mining.pool import ConflictPool
from neuralsat.abstraction.bounding.mining.resolution import strengthen
from neuralsat.abstraction.representation.state.cache import BoundCache
from neuralsat.search.domains.batch import DomainBatch
from neuralsat.search.domains.storage import DomainStorage
from .test_pipeline import fixture


class ConflictPoolTests(unittest.TestCase):
    # Preserve root scope and learned clause identities across domain queue updates.
    def setUp(self):
        # Require GPU tensors and allocate a complete two-decision activation history.
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required.')
        self.settings = replace(DEFAULTS, hidden_mining='certified', mining_max_cuts=4, conflict_max_cuts=4)
        _, self.graph, self.inputs, _ = fixture()
        cache = BoundCache({
            ('split', 'node'): torch.zeros(2, 2, device='cuda', dtype=torch.long),
            ('split', 'coordinate'): torch.zeros(2, 2, device='cuda', dtype=torch.long),
            ('split', 'point'): torch.zeros(2, 2, device='cuda'),
            ('split', 'sign'): torch.tensor([[-1., 0.], [-1., 0.]], device='cuda'),
            ('certified', ('verification',)): torch.tensor([[0.4, 0.6], [0.1, 0.2]], device='cuda'),
        })
        self.batch = DomainBatch.root(self.inputs, torch.zeros(2, device='cuda'), cache, self.settings)
        self.selected = torch.tensor([True, False], device='cuda')

    def test_input_restrictions_and_nonzero_splits_are_not_shared(self):
        # Reject certificates that depend on conditions absent from a root-scoped phase clause.
        restricted = self.batch.select(torch.arange(2, device='cuda'))
        restricted.tensors['input_lower', 'input'][0, 0] += 0.1
        pool = ConflictPool(self.graph, self.inputs, self.settings)
        pool.observe(restricted, self.selected)
        self.assertEqual(pool.records, {})
        nonzero = self.batch.select(torch.arange(2, device='cuda'))
        nonzero.tensors['cache', 'split', 'point'][0, 0] = 0.1
        pool.observe(nonzero, self.selected)
        self.assertEqual(pool.records, {})

    def test_longer_clause_grows_storage_without_moving_beta_slots(self):
        # Append a longer learned phase history while preserving old clauses and their multipliers.
        pool = ConflictPool(self.graph, self.inputs, self.settings)
        pool.observe(self.batch, self.selected)
        cache = self.batch.cache
        pool.apply(self.batch, cache)
        self.batch.retain(cache)
        pool.release(self.batch)
        beta_key = ('cache', 'beta', ('verification',), '__hidden_indicator@search')
        self.batch.tensors[beta_key] = torch.zeros(2, 2, 4, device='cuda')
        self.batch.tensors[beta_key][0, :, 0] = 0.7
        storage = DomainStorage(self.batch, self.settings)
        child = self.batch.select(torch.tensor([0], device='cuda'))
        child.tensors['cache', 'split', 'coordinate'][0, 0] = 1
        child.tensors['cache', 'split', 'coordinate'][0, 1] = 2
        child.tensors['cache', 'split', 'sign'][0, 1] = -1
        pool.observe(child, torch.tensor([True], device='cuda'))
        inherited = child.cache
        pool.apply(child, inherited)
        child.retain(inherited)
        pool.release(child)
        storage.append(child)
        selected = storage.select(torch.tensor([0, 2]))
        refreshed = selected.cache
        pool.apply(selected, refreshed)
        selected.retain(refreshed)
        node_key = ('cache', 'mining', ('verification',), 'indicator@search/node')
        active_key = ('cache', 'mining', ('verification',), 'indicator@search/active')
        self.assertEqual(selected.tensors[node_key].shape[-1], 2)
        self.assertTrue(bool((selected.tensors[node_key][0, :, 0, 1] == -1).all()))
        self.assertTrue(bool(selected.tensors[active_key][0, :, 1].all()))
        self.assertTrue(bool(selected.tensors[active_key][1, :, 1].all()))
        torch.testing.assert_close(selected.tensors[beta_key][:, :, 0], torch.full((2, 2), 0.7, device='cuda'))

    def test_complementary_singletons_cover_the_entire_domain(self):
        # Restore the weaker certificate when complementary singletons resolve to an empty clause.
        first = (((1, 0, 1),), torch.tensor([0.4, 0.8], device='cuda'))
        resolved = strengthen(((1, 0, -1),), torch.tensor([0.6, 0.3], device='cuda'), [first])
        self.assertEqual(resolved[0][0], ())
        torch.testing.assert_close(resolved[0][1], torch.tensor([0.4, 0.3], device='cuda'))

    def test_empty_root_history_retains_certificate(self):
        # Represent a reverified whole-root exclusion without confusing it with unsupported phase histories.
        self.batch.tensors['cache', 'split', 'sign'].zero_()
        pool = ConflictPool(self.graph, self.inputs, self.settings)
        pool.observe(self.batch, self.selected)
        cache = self.batch.cache
        pool.apply(self.batch, cache)
        rhs = cache.tensors['mining', ('verification',), 'indicator@search/rhs']
        torch.testing.assert_close(rhs[0, :, 0], torch.full((2,), -1., device='cuda'))
        certificate = cache.tensors['mining', ('verification',), 'indicator@search/certificate']
        torch.testing.assert_close(certificate[0, :, 0], torch.tensor([0.4, 0.6], device='cuda'))

    def test_replacement_resets_only_changed_root_multipliers(self):
        # Reuse clause slots without applying another root's stale learned multipliers.
        settings = replace(self.settings, conflict_max_cuts=1)
        pool = ConflictPool(self.graph, self.inputs, settings)
        source = self.batch.select(torch.arange(2, device='cuda'))
        source.tensors['cache', 'split', 'coordinate'][:, 1] = 1
        source.tensors['cache', 'split', 'sign'][:, 1] = -1
        pool.observe(source, torch.ones(2, device='cuda', dtype=torch.bool))
        cache = source.cache
        pool.apply(source, cache)
        beta_key = ('beta', ('verification',), '__hidden_indicator@search')
        cache.tensors[beta_key] = torch.full((2, 2, 1), .7, device='cuda')
        source.retain(cache)
        pool.release(source)
        child = source.select(torch.tensor([0], device='cuda'))
        child.tensors['cache', 'split', 'sign'][:, 1] = 0
        pool.observe(child, torch.ones(1, device='cuda', dtype=torch.bool))
        selected = source.select(torch.tensor([1, 0, 1], device='cuda'))
        refreshed = selected.cache
        pool.apply(selected, refreshed)
        torch.testing.assert_close(refreshed.tensors[beta_key][:, :, 0],
                                   torch.tensor([[.7, .7], [0., 0.], [.7, .7]], device='cuda'))
        selected.retain(refreshed)
        pool.release(selected)
        generation = ('cache', 'mining', ('verification',), 'search_generation')
        self.assertEqual(selected.tensors[generation].flatten().tolist(), [1, 2, 1])
        storage = DomainStorage(selected, settings)
        queued = storage.select(torch.tensor([1, 0]))
        self.assertEqual(queued.tensors[generation].flatten().tolist(), [2, 1])
