from dataclasses import replace
import unittest
import torch
from neuralsat.settings import DEFAULTS
from neuralsat.abstraction import Bounds
from neuralsat.abstraction.representation.state.cache import BoundCache
from neuralsat.search.domains.batch import DomainBatch
from neuralsat.search.domains.storage import DomainStorage
from neuralsat.search.domains.scheduling import schedulers


class FIFOTests(unittest.TestCase):
    # Check insertion-order scheduling across segmented queue replacements and candidate permutations.
    def setUp(self):
        # Use small host segments to force physical compaction without involving bound computation.
        self.settings = replace(DEFAULTS, domain_order='fifo', domain_pin_memory=False, domain_chunk_rows=2)
        self.scheduler = schedulers.resolve('fifo')

    def batch(self, start, count):
        # Label every domain with its insertion identity for exact scheduling assertions.
        values = torch.arange(start, start+count, dtype=torch.float64)
        return DomainBatch.root({'x': Bounds(values, values+1)}, values, BoundCache(), self.settings)

    def test_replacement_and_permuted_candidates(self):
        # Select old surviving domains before newly appended children after scattered replacement.
        storage = DomainStorage(self.batch(0, 6), self.settings)
        storage.replace(torch.tensor([1, 4]), self.batch(6, 3))
        candidates = torch.tensor([4, 1, 6, 0, 5, 3, 2])
        chosen = self.scheduler.select(storage, candidates, 5, None)
        torch.testing.assert_close(storage.values(('bound',))[chosen], torch.tensor([0., 2., 3., 5., 6.], dtype=torch.float64))
        storage.replace(torch.tensor([0, 3]), self.batch(9, 1))
        chosen = self.scheduler.select(storage, torch.arange(len(storage)).flip(0), len(storage), None)
        torch.testing.assert_close(storage.values(('bound',))[chosen], torch.tensor([2., 5., 6., 7., 8., 9.], dtype=torch.float64))

    def test_only_eligible_domains_and_empty_request(self):
        # Keep FIFO ordering within the supplied eligibility subset and permit an empty selection.
        storage = DomainStorage(self.batch(0, 7), self.settings)
        storage.columns['terminal',][torch.tensor([0, 2, 3])] = True
        eligible = (~storage.values(('terminal',))).nonzero().flatten().flip(0)
        chosen = self.scheduler.select(storage, eligible, 3, None)
        torch.testing.assert_close(storage.values(('bound',))[chosen], torch.tensor([1., 4., 5.], dtype=torch.float64))
        self.assertEqual(self.scheduler.select(storage, eligible, 0, None).numel(), 0)
        self.assertEqual(self.scheduler.select(storage, torch.empty(0, dtype=torch.long), 0, None).numel(), 0)
