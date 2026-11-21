from dataclasses import replace
import unittest
import torch
from neuralsat.settings import DEFAULTS
from neuralsat.abstraction import Bounds
from neuralsat.abstraction.representation.state.cache import BoundCache
from neuralsat.search.domains.batch import DomainBatch
from neuralsat.search.domains.storage import DomainStorage


class SegmentedStorageTests(unittest.TestCase):
    # Verify host queue growth and compaction without copying the existing cache frontier.
    def setUp(self):
        # Use small byte budgets to force segment boundaries and lazy feature widening.
        self.settings = replace(DEFAULTS, domain_chunk_rows=4, domain_chunk_bytes=64,
                                domain_transfer_bytes=32, domain_pin_memory=False)
        self.beta = ('cache', 'beta', 'goal', 'split')
        self.slope = ('cache', 'slope', 'goal', 'relu')

    def batch(self, start, count, width=1):
        # Construct recognizable rows with exact integer identities and expandable beta slots.
        values = torch.arange(start, start+count, dtype=torch.float64)
        cache = BoundCache({('beta', 'goal', 'split'): values[:, None].expand(-1, width).clone(),
                            ('slope', 'goal', 'relu'): values[:, None, None].expand(-1, 2, 3).clone()})
        return DomainBatch.root({'x': Bounds(values, values+1)}, values, cache, self.settings)

    def test_row_growth_keeps_existing_buffers(self):
        # Append beyond many segment boundaries without relocating any previously stored tensors.
        storage = DomainStorage(self.batch(0, 7), self.settings)
        originals = {key: [(segment, segment.value.data_ptr()) for segment in column.segments]
                     for key, column in storage.columns.items()}
        storage.append(self.batch(7, 17))
        for key, segments in originals.items():
            for segment, address in segments:
                self.assertTrue(any(segment is existing for existing in storage.columns[key].segments))
                self.assertEqual(segment.value.data_ptr(), address)
        torch.testing.assert_close(storage.values(('bound',)), torch.arange(24, dtype=torch.float64))
        for column in storage.columns.values():
            for segment in column.segments:
                if segment.value is not None:
                    row_bytes = segment.value[0].numel()*segment.value.element_size()
                    self.assertLessEqual(segment.value.numel()*segment.value.element_size(), max(64, row_bytes))

    def test_width_growth_is_lazy_and_compaction_is_aligned(self):
        # Pad old beta rows only on access and widen bounded touched segments during compaction.
        storage = DomainStorage(self.batch(0, 7), self.settings)
        segment = storage.columns[self.beta].segments[0]
        address = segment.value.data_ptr()
        storage.append(self.batch(7, 3, 20))
        self.assertEqual(segment.value.shape[1], 1)
        self.assertEqual(segment.value.data_ptr(), address)
        values = storage.values(self.beta)
        self.assertEqual(values.shape, (10, 20))
        self.assertFalse(values[:7, 1:].any())
        storage.replace(torch.tensor([1, 5, 8]), self.batch(10, 2, 20))
        restored = storage.select(torch.arange(len(storage)))
        expected = torch.tensor([0, 2, 3, 4, 6, 7, 9, 10, 11], dtype=torch.float64)
        torch.testing.assert_close(restored.tensors['bound',].sort().values, expected)
        torch.testing.assert_close(restored.tensors[self.beta][:, 0], restored.tensors['bound',])
        torch.testing.assert_close(restored.tensors[self.slope][:, 0, 0], restored.tensors['bound',])
        for block in storage.columns[self.beta].segments:
            if block.value is not None and block.value.shape[1] == 20:
                self.assertEqual(block.stop-block.start, 1)

    def test_new_fields_and_terminal_updates(self):
        # Keep missing certificates inactive and preserve indexed writes through the column facade.
        storage = DomainStorage(self.batch(0, 4), self.settings)
        child = self.batch(4, 2)
        key = ('cache', 'certified', 'goal')
        child.tensors[key] = torch.ones(2, 1)
        storage.append(child)
        self.assertTrue(torch.isneginf(storage.values(key)[:4]).all())
        torch.testing.assert_close(storage.values(key)[4:], torch.ones(2, 1))
        storage.columns['terminal',][torch.tensor([0, 3, 5])] = True
        self.assertEqual(storage.values(('terminal',)).tolist(), [True, False, False, True, False, True])
        torch.testing.assert_close(storage.order[torch.tensor([5, 0, 3])], torch.tensor([5, 0, 3]))

    def test_column_indexing_matches_row_tensor_semantics(self):
        # Preserve integer, slice, Boolean-mask, and broadcast row assignments.
        storage = DomainStorage(self.batch(0, 7), self.settings)
        column = storage.columns[self.slope]
        expected = storage.values(self.slope)
        mask = torch.tensor([False, True, False, True, False, False, True])
        torch.testing.assert_close(column[mask], expected[mask])
        torch.testing.assert_close(column[2], expected[2])
        torch.testing.assert_close(column[-1], expected[-1])
        torch.testing.assert_close(column[1:6:2], expected[1:6:2])
        column[mask] = 3.
        expected[mask] = 3.
        column[2] = torch.arange(3, dtype=torch.float64)
        expected[2] = torch.arange(3, dtype=torch.float64)
        column[:2] = torch.ones(2, 3, dtype=torch.float64)
        expected[:2] = torch.ones(2, 3, dtype=torch.float64)
        torch.testing.assert_close(column.materialize(), expected)
        with self.assertRaises(IndexError):
            column[mask[:2]] = 0.

    def test_invalid_schema_is_atomic(self):
        # Reject incompatible fields before changing logical feature widths or stored rows.
        storage = DomainStorage(self.batch(0, 4), self.settings)
        bad = self.batch(4, 2, 20)
        bad.tensors[self.slope] = torch.zeros(2, 5, 3, dtype=torch.float64)
        with self.assertRaises(ValueError):
            storage.append(bad)
        self.assertEqual(storage.columns[self.beta].features, (1,))
        self.assertEqual(len(storage), 4)
        for indices in (torch.tensor([1, 1]), torch.tensor([4]), torch.tensor([-1])):
            with self.assertRaises(IndexError):
                storage.replace(indices, self.batch(4, 1))
        self.assertEqual(len(storage), 4)

    def test_duplicate_reads_and_complete_removal(self):
        # Preserve arbitrary gather ordering and release the cover when all rows are removed.
        storage = DomainStorage(self.batch(0, 7), self.settings)
        indices = torch.tensor([6, 0, 6, 2, 1])
        torch.testing.assert_close(storage.select(indices).tensors['bound',], indices.double())
        storage.replace(torch.arange(7), self.batch(7, 1).select(torch.empty(0, dtype=torch.long)))
        self.assertEqual(len(storage), 0)
        self.assertTrue(all(not column.segments for column in storage.columns.values()))
        storage.append(self.batch(10, 1))
        torch.testing.assert_close(storage.values(('bound',)), torch.tensor([10.], dtype=torch.float64))
