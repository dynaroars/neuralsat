import unittest
import torch
from neuralsat.abstraction.constraints.affine.predicates import PredicateConstraint
from neuralsat.abstraction.constraints.affine.phase_relation import PhaseRelation
from neuralsat.abstraction.bounding.joint.selection import select


class JointSelectionTests(unittest.TestCase):
    # Preserve condition-specific masks and derivatives when selecting joint subproblem batches.
    def test_predicate_subclass_retains_masks_and_precision(self):
        # Keep inactive and self-predicate multipliers disabled after float32 coefficients are promoted.
        coefficients = torch.arange(12, device='cuda', dtype=torch.float32).reshape(2, 3, 2)
        active = torch.tensor([[True, True, False], [False, True, True]], device='cuda')
        original = PredicateConstraint('predicates', {'x': coefficients}, coefficients.new_zeros(2, 3), active)
        indices = torch.tensor([1], device='cuda')
        chosen = select(original, indices, 2, torch.float64)
        multipliers = torch.ones(1, 3, 3, device='cuda', dtype=torch.float64, requires_grad=True)
        terms, bias = chosen.terms(multipliers)
        expected = PredicateConstraint('predicates', {'x': coefficients[indices].double()}, bias.new_zeros(1, 3), active[indices])
        reference, _ = expected.terms(multipliers)
        torch.testing.assert_close(terms['x'], reference['x'])
        self.assertIsInstance(chosen, PredicateConstraint)

    def test_phase_equality_selection_preserves_history(self):
        # Slice phase guards directly without losing active slots or widening the parent batch.
        tensors = {'node': torch.tensor([[0], [0]], device='cuda'),
                   'sign': torch.tensor([[1.], [-1.]], device='cuda'),
                   'point': torch.zeros(2, 1, device='cuda'),
                   'coordinate': torch.zeros(2, 1, device='cuda', dtype=torch.long)}
        original = PhaseRelation('before', 'after', 0, tensors, torch.zeros(2, 1, device='cuda'))
        indices = torch.tensor([1], device='cuda')
        chosen = select(original, indices, 2, torch.float64)
        multiplier = torch.tensor([[[2., 1.]]], device='cuda', dtype=torch.float64)
        terms, _ = chosen.terms(multiplier)
        torch.testing.assert_close(terms['before'], multiplier.new_tensor([[[-1.]]]))
        torch.testing.assert_close(terms['after'], multiplier.new_tensor([[[1.]]]))
        self.assertEqual(chosen.rhs.shape[0], 1)
