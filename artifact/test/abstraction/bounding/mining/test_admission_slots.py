import unittest
import torch
from neuralsat.abstraction.bounding.mining.admission import Admission


class AdmissionStampTests(unittest.TestCase):
    # Retain monotone slot identities when subsumption retires and later reuses trailing slots.
    def test_trim_and_reuse_stamp(self):
        # Never reuse a trimmed slot with the generation of its earlier unrelated clause.
        bank = Admission([], 3)
        bank.add(((0, 0, 1),), torch.tensor([1.]))
        bank.add(((0, 0, 1), (0, 1, 1)), torch.tensor([2.]))
        first = bank.slot_generations[1]
        bank.add(((0, 0, 1),), torch.tensor([3.]))
        retired = bank.slot_generations[1]
        self.assertEqual(len(bank.entries), 1)
        self.assertGreater(retired, first)
        bank.add(((0, 2, 1),), torch.tensor([2.]))
        self.assertGreater(bank.slot_generations[1], retired)
        self.assertEqual(bank.slot_generations[0], 1)
        self.assertEqual(len(bank.entries), 2)
