from dataclasses import replace
from types import SimpleNamespace
import unittest
import torch
from neuralsat.settings import DEFAULTS
from neuralsat.abstraction.bounding.mining.context import CertifiedScore
from neuralsat.abstraction.constraints.affine.score import identity
from neuralsat.abstraction.representation.state.relaxation import BoundState
from neuralsat.abstraction.bounding.mining.admission import Admission
from neuralsat.abstraction.bounding.mining.dominance import comparisons


class DominanceTests(unittest.TestCase):
    # Preserve real certificate values while optionally preferring shorter positive verification clauses.
    def test_positive_short_clause_retires_stronger_long_clause(self):
        # Replace a stronger numeric certificate only when both clauses prove every affected row positive.
        bank = Admission([], 5, comparisons.resolve('positive'))
        short, long = ((0, 0, 1),), ((0, 0, 1), (0, 1, 1))
        bank.add(long, torch.tensor([.5]))
        generation = bank.generation
        bank.add(short, torch.tensor([.001]))
        self.assertEqual(set(bank.lookup), {short})
        torch.testing.assert_close(bank.entries[bank.lookup[short]][1], torch.tensor([.001]))
        self.assertGreater(bank.generation, generation)
        self.assertEqual(bank.slot_generations[bank.lookup[short]], bank.generation)
        self.assertFalse(bank.add(long, torch.tensor([.9])))

    def test_mixed_rows_require_componentwise_dominance(self):
        # Retain clauses when positive certificates occur in different objective rows.
        bank = Admission([], 5, comparisons.resolve('positive'))
        short, long = ((0, 0, 1),), ((0, 0, 1), (0, 1, 1))
        bank.add(long, torch.tensor([.5, -.1]))
        bank.add(short, torch.tensor([.001, -.2]))
        self.assertEqual(len(bank.lookup), 2)
        self.assertFalse(comparisons.resolve('positive')(torch.tensor([.1, -.1]), torch.tensor([-.1, .1])))
        bank.add(short, torch.tensor([.001, -.05]))
        self.assertEqual(set(bank.lookup), {short})
        torch.testing.assert_close(bank.entries[bank.lookup[short]][1], torch.tensor([.001, -.05]))

    def test_zero_does_not_replace_positive(self):
        # Keep a positive certificate when the shorter clause only reaches the boundary.
        bank = Admission([], 5, comparisons.resolve('positive'))
        short, long = ((0, 0, 1),), ((0, 0, 1), (0, 1, 1))
        bank.add(long, torch.tensor([.5]))
        bank.add(short, torch.tensor([0.]))
        self.assertEqual(len(bank.lookup), 2)

    def test_numeric_default_is_unchanged(self):
        # Preserve stronger numeric supersets by default and reject unknown configuration values.
        self.assertEqual(DEFAULTS.conflict_subsumption, 'numeric')
        bank = Admission([], 5)
        bank.add(((0, 0, 1), (0, 1, 1)), torch.tensor([.5]))
        bank.add(((0, 0, 1),), torch.tensor([.001]))
        self.assertEqual(len(bank.lookup), 2)
        with self.assertRaises(ValueError):
            replace(DEFAULTS, conflict_subsumption='unknown')

    def test_duplicate_maximum_and_resolution_remain_numeric(self):
        # Merge duplicates by their actual maximum and resolve siblings with their actual minimum.
        bank = Admission([], 5, comparisons.resolve('positive'))
        clause = ((0, 0, 1),)
        bank.add(clause, torch.tensor([.001, .7]))
        generation = bank.generation
        bank.add(clause, torch.tensor([.5, .2]))
        torch.testing.assert_close(bank.entries[bank.lookup[clause]][1], torch.tensor([.5, .7]))
        self.assertEqual(bank.generation, generation)
        bank.add(((0, 0, -1),), torch.tensor([.1, .8]))
        self.assertEqual(set(bank.lookup), {()})
        torch.testing.assert_close(bank.entries[bank.lookup[()]][1], torch.tensor([.1, .7]))

    def test_score_uses_smaller_actual_certificate(self):
        # Cap future cut-assisted bounds by the replacement certificate rather than its retired predecessor.
        cut = SimpleNamespace(name='cut', certified_floor=torch.full((1, 1), -torch.inf), data={'active': torch.ones(1, 1, 1, dtype=torch.bool),
                                               'certificate': torch.tensor([[[.001]]])})
        state = BoundState(beta={'cut': torch.ones(1, 1, 1)})
        result = CertifiedScore(identity, (cut,))(torch.tensor([[.8]]), state)
        torch.testing.assert_close(result, torch.tensor([[.001]]))
