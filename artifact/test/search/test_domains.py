from dataclasses import replace
import unittest
import torch
from neuralsat.settings import DEFAULTS
from neuralsat.abstraction.bounding.intervals.bounds import Bounds
from neuralsat.abstraction.representation.state.cache import BoundCache
from neuralsat.search.domains.batch import DomainBatch
from neuralsat.search.domains.storage import DomainStorage
from neuralsat.search.policies.width import Width
from neuralsat.search.domains.scheduling import schedulers


class DomainTests(unittest.TestCase):
    # Check that storage growth and branch selection preserve every field's subproblem identity.
    def setUp(self):
        # Build distinct GPU domains with recognizable cached parameters and scalar inputs.
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required.')
        self.settings = replace(DEFAULTS, domain_initial_capacity=2)
        lower = torch.arange(7, device='cuda', dtype=torch.float64)
        cache = BoundCache({('slope', 'objective', 'relu'): lower[:, None, None].expand(-1, 2, 3).clone(),
                            ('beta', 'objective', 'split'): lower[:, None].clone()})
        self.batch = DomainBatch.root({'x': Bounds(lower, lower+1)}, lower.clone(), cache, self.settings)

    def test_growth_replacement_preserves_state_and_dtype(self):
        # Replace scattered parents with their children and verify the entire aligned domain cover.
        storage = DomainStorage(self.batch, self.settings)
        chosen = torch.tensor([1, 5, 3])
        parents = storage.select(chosen)
        children = Width().split(parents).children
        torch.testing.assert_close(storage.values(('bound',)), torch.arange(7, dtype=torch.float64))
        storage.replace(chosen, children)
        expected = torch.tensor([0, 2, 4, 6, 1, 1, 5, 5, 3, 3], dtype=torch.float64).sort().values
        torch.testing.assert_close(storage.values(('bound',)).sort().values, expected)
        restored = storage.select(torch.arange(len(storage)))
        torch.testing.assert_close(restored.tensors['cache', 'slope', 'objective', 'relu'][:, 0, 0], restored.tensors['bound',])
        torch.testing.assert_close(restored.tensors['cache', 'beta', 'objective', 'split'][:, 0], restored.tensors['bound',])
        self.assertEqual(storage.values(('objective',)).dtype, torch.int64)
        self.assertEqual(len(storage), 10)

    def test_child_partition_history_and_no_parent_mutation(self):
        # Verify that each child pair exactly covers its parent and records complementary decisions.
        children = Width().split(self.batch).children
        lower, upper = children.inputs['x'].lower, children.inputs['x'].upper
        torch.testing.assert_close(lower[::2], self.batch.inputs['x'].lower)
        torch.testing.assert_close(upper[1::2], self.batch.inputs['x'].upper)
        torch.testing.assert_close(upper[::2], lower[1::2])
        self.assertTrue((children.tensors['depth',] == 1).all())
        self.assertTrue((self.batch.tensors['depth',] == 0).all())
        self.assertTrue(children.tensors['history_side',][1::2, 0].all())
        self.assertFalse(children.tensors['history_side',][::2, 0].any())

    def test_stack_order_survives_growth_and_scattered_replacement(self):
        # Preserve insertion order when a stack shares compacted storage with arbitrary parent removal.
        storage = DomainStorage(self.batch, self.settings)
        children = Width().split(storage.select(torch.tensor([1, 5, 3]))).children
        storage.replace(torch.tensor([1, 5, 3]), children)
        candidates = torch.arange(len(storage))
        chosen = schedulers.resolve('lifo').select(storage, candidates, 6, None)
        torch.testing.assert_close(storage.order[chosen], torch.arange(7, 13))
        torch.testing.assert_close(storage.values(('bound',))[chosen], torch.tensor([1., 1., 5., 5., 3., 3.], dtype=torch.float64))
        storage.replace(chosen, children.select(torch.empty(0, dtype=torch.long, device='cuda')))
        chosen = schedulers.resolve('lifo').select(storage, torch.arange(len(storage)), 4, None)
        torch.testing.assert_close(storage.order[chosen], torch.tensor([0, 2, 4, 6]))

    def test_stack_selection_respects_eligible_subset(self):
        # Skip ineligible new domains without changing the relative age of eligible domains.
        storage = DomainStorage(self.batch, self.settings)
        chosen = schedulers.resolve('lifo').select(storage, torch.tensor([0, 2, 4, 6]), 2, None)
        torch.testing.assert_close(chosen, torch.tensor([4, 6]))

    def test_slope_storage_rounding_preserves_other_columns(self):
        # Match reference half-rounded slopes while retaining queue dtype and exact non-slope state.
        key = ('cache', 'slope', 'objective', 'relu')
        self.batch.tensors[key] += 0.00013
        original = self.batch.tensors[key].clone()
        preserved = DomainStorage(self.batch, self.settings)
        rounded = DomainStorage(self.batch, replace(self.settings, slope_cache_dtype='float16'))
        torch.testing.assert_close(preserved.values(key), original.cpu(), rtol=0, atol=0)
        torch.testing.assert_close(rounded.values(key), original.half().to(original.dtype).cpu(), rtol=0, atol=0)
        self.assertEqual(rounded.values(key).dtype, original.dtype)
        self.assertFalse(torch.equal(rounded.values(key), preserved.values(key)))
        for field in self.batch.tensors.keys()-{key}:
            torch.testing.assert_close(rounded.values(field), preserved.values(field), rtol=0, atol=0)
