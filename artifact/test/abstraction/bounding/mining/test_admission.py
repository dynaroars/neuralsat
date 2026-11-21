import unittest
import torch
from neuralsat.abstraction.bounding.mining.admission import Admission


class AdmissionTests(unittest.TestCase):
    # Check bounded clause replacement with certificate-aware subsumption and stable identities.
    def test_full_bank_accepts_shorter_clause(self):
        # Replace a long clause at capacity without requiring an unused slot.
        entries = []
        bank = Admission(entries, 1)
        bank.add(((0, 0, 1), (0, 1, 1)), torch.tensor([1.]))
        bank.add(((0, 2, 1),), torch.tensor([.5]))
        self.assertEqual(entries[0][0], ((0, 2, 1),))
        self.assertEqual(bank.generation, 2)

    def test_subsumption_requires_certificate_dominance(self):
        # Preserve a longer stronger certificate until its shorter counterpart covers the same bound.
        entries = []
        bank = Admission(entries, 5)
        long = ((0, 0, 1), (0, 1, 1))
        short = ((0, 0, 1),)
        bank.add(long, torch.tensor([2., 1.]))
        bank.add(short, torch.tensor([1., 2.]))
        self.assertEqual(len(bank.lookup), 2)
        bank.add(short, torch.tensor([3., 3.]))
        torch.testing.assert_close(entries[bank.lookup[short]][1], torch.tensor([3., 3.]))
        self.assertEqual(len(bank.lookup), 1)

    def test_subsumed_slots_do_not_move_other_clauses(self):
        # Retire dominated clauses without moving an unrelated multiplier slot.
        entries = []
        bank = Admission(entries, 5)
        bank.add(((0, 0, 1), (0, 1, 1)), torch.tensor([1.]))
        bank.add(((0, 0, 1), (0, 2, 1)), torch.tensor([1.]))
        other = ((0, 3, 1),)
        bank.add(other, torch.tensor([2.]))
        slot = bank.lookup[other]
        bank.add(((0, 0, 1),), torch.tensor([2.]))
        self.assertEqual(bank.lookup[other], slot)
        self.assertIsNone(entries[1])
        self.assertEqual(bank.generation, 4)

    def test_duplicate_certificate_keeps_generation(self):
        # Improve identical-clause certificates componentwise without resetting unchanged multipliers.
        bank = Admission([], 2)
        clause = ((0, 0, 1),)
        bank.add(clause, torch.tensor([1., 3.], dtype=torch.float64))
        bank.add(clause, torch.tensor([2., 2.], dtype=torch.float64))
        torch.testing.assert_close(bank.entries[0][1], torch.tensor([2., 3.], dtype=torch.float64))
        self.assertEqual(bank.generation, 1)

    def test_resolution_at_capacity(self):
        # Resolve complementary clauses even when the bank has no free slot.
        bank = Admission([], 1)
        bank.add(((0, 0, 1),), torch.tensor([2.]))
        bank.add(((0, 0, -1),), torch.tensor([3.]))
        self.assertEqual(bank.entries[0][0], ())
        torch.testing.assert_close(bank.entries[0][1], torch.tensor([2.]))
