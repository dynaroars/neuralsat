from types import SimpleNamespace
import unittest
import torch
from neuralsat.abstraction.bounding.mining.bank import constraint
from neuralsat.abstraction.bounding.mining.context import CertifiedScore
from neuralsat.abstraction.constraints.hidden.sparse import allocate, HiddenCuts
from neuralsat.abstraction.constraints.hidden.indicator import propagate
from neuralsat.abstraction.constraints.affine.splits import SplitConstraint
from neuralsat.abstraction.bounding.intervals.bounds import Bounds
from neuralsat.abstraction.representation.graph.structure import Graph, Node
from neuralsat.abstraction.operators.activation.relu import ReLU
from neuralsat.abstraction.operators.batch import BatchLift


def context(signs, points=None, shape=(2,), lifted=False):
    # Build explicit phase histories with two activation consumers sharing the same preactivation.
    sign = torch.tensor(signs, device='cuda', dtype=torch.float64)
    lower = torch.zeros((len(sign), *shape), device='cuda', dtype=torch.float64)
    value = Bounds(lower, lower)
    operator = BatchLift(ReLU()) if lifted else ReLU()
    graph = Graph(('x',), (Node('a', operator, ('x',)), Node('b', operator, ('x',))))
    coordinates = torch.arange(sign.shape[1], device='cuda').expand_as(sign).long() % lower[0].numel()
    tensors = {'sign': sign, 'point': torch.zeros_like(sign) if points is None else torch.tensor(points, device='cuda'),
               'node': torch.zeros_like(sign, dtype=torch.long), 'coordinate': coordinates}
    split = SplitConstraint(('x',), {'x': torch.Size(shape)}, tensors)
    return SimpleNamespace(graph=graph, bounds={'x': value, 'a': value, 'b': value}, constraints=(split,))


def literals(batch=1):
    # Allocate two objective rows and stable cut slots containing both shared activation consumers.
    data = allocate(torch.zeros(batch, 2, device='cuda', dtype=torch.float64), 2, 2)
    data['node'][..., 0] = 0
    data['node'][..., 1] = 1
    data['coordinate'][..., 0] = 0
    data['coordinate'][..., 1] = 1
    data['coefficient'][..., 0] = 2
    data['coefficient'][..., 1] = -3
    data['rhs'].fill_(.25)
    data['active'].fill_(True)
    data['certificate'].fill_(.5)
    return data


class FixedPhaseTests(unittest.TestCase):
    # Substitute only explicit consistent history phases and preserve all objective-scoped cut metadata.
    def setUp(self):
        # Exercise sparse substitution on the same CUDA device as the bound engine.
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required.')

    def test_phase_masks_use_bytes_without_losing_conflicts(self):
        # Store all four phase codes in one byte while combining repeated coordinates and constraints.
        from neuralsat.abstraction.bounding.mining.history_phases import collect
        first = context([[1., -1., -1., -1.], [0., 0., 0., 0.]], shape=(2,))
        masks = collect(first.constraints)['x']
        self.assertEqual(masks.dtype, torch.uint8)
        self.assertEqual(masks.element_size(), 1)
        torch.testing.assert_close(masks, torch.tensor([[3, 2], [0, 0]], device='cuda', dtype=torch.uint8))
        second = context([[0., 1.], [-1., 1.]], shape=(2,))
        combined = collect(first.constraints+second.constraints)['x']
        torch.testing.assert_close(combined, torch.tensor([[3, 3], [2, 1]], device='cuda', dtype=torch.uint8))

    def test_shared_consumers_and_objectives_preserve_slots(self):
        # Apply inactive and active phases to all consumers without mutating stored bank facts.
        current = context([[1., -1.], [-1., 1.]])
        data = literals(2)
        original = {name: value.clone() for name, value in data.items()}
        cut = constraint(current, 'indicator@search', data)
        torch.testing.assert_close(cut.data['coefficient'], torch.zeros_like(data['coefficient']))
        expected = data['rhs'].clone()
        expected[0] += 3
        expected[1] -= 2
        torch.testing.assert_close(cut.data['rhs'], expected)
        for name, value in original.items():
            torch.testing.assert_close(data[name], value)
        for name in ('node', 'coordinate', 'active', 'certificate'):
            self.assertIs(cut.data[name], data[name])
        self.assertEqual(cut.name, '__hidden_indicator@search')

    def test_noncontiguous_banks_preserve_substitution(self):
        # Update logical cut slots correctly when objective and cut axes are stored as views.
        current = context([[1., -1.]])
        data = {name: value.transpose(1, 2) for name, value in literals().items()}
        self.assertFalse(data['coefficient'].is_contiguous())
        cut = constraint(current, 'indicator@search', data)
        torch.testing.assert_close(cut.data['coefficient'], torch.zeros_like(data['coefficient']))
        torch.testing.assert_close(cut.data['rhs'], data['rhs']+3)
        self.assertTrue(bool((data['coefficient'][..., 0] == 2).all()))

    def test_zero_bounds_without_history_stay_unknown(self):
        # Zero-valued intervals alone must not choose a phase or change stored indicator clauses.
        current = context([[0., 0.]])
        data = literals()
        actual = constraint(current, 'indicator@search', data)
        torch.testing.assert_close(actual.data['coefficient'], data['coefficient'])
        torch.testing.assert_close(actual.data['rhs'], data['rhs'])

    def test_contradictory_histories_stay_unknown(self):
        # Opposite closed sign histories at the same zero coordinate must not manufacture emptiness.
        current = context([[1., -1.]], shape=(1,))
        data = literals()
        data['coordinate'].zero_()
        actual = constraint(current, 'indicator@search', data)
        torch.testing.assert_close(actual.data['coefficient'], data['coefficient'])
        torch.testing.assert_close(actual.data['rhs'], data['rhs'])

    def test_nonzero_thresholds_require_phase_implication(self):
        # A positive upper split or negative lower split cannot fix its activation phase.
        current = context([[1., -1.]], points=[[.1, -.1]])
        data = literals()
        actual = constraint(current, 'indicator@search', data)
        torch.testing.assert_close(actual.data['coefficient'], data['coefficient'])
        current = context([[1., -1.]], points=[[-.1, .1]])
        self.assertFalse(constraint(current, 'indicator@search', data).data['coefficient'].any())

    def test_model_batch_axes_and_value_cuts(self):
        # Preserve flattened model-sample coordinates while leaving nonindicator inequalities unchanged.
        current = context([[1., -1.]], shape=(2, 1), lifted=True)
        data = literals()
        self.assertFalse(constraint(current, 'indicator@search', data).data['coefficient'].any())
        self.assertIs(constraint(current, 'value', data).data, data)

    def test_history_removal_rebuilds_original_clause(self):
        # Shortened-history replay must restore the literal removed by an earlier conditional substitution.
        data = literals()
        fixed = constraint(context([[1., -1.]]), 'indicator@search', data)
        replay = constraint(context([[0., 0.]]), 'indicator@search', data)
        self.assertFalse(fixed.data['coefficient'].any())
        torch.testing.assert_close(replay.data['coefficient'], data['coefficient'])

    def test_constant_contradiction_has_independent_certificate_floor(self):
        # A cut excluding the entire current region certifies it even when every learned multiplier is zero.
        current = context([[1.]], shape=(1,))
        data = allocate(torch.zeros(1, 1, device='cuda', dtype=torch.float64), 2, 1)
        data['node'].zero_()
        data['rhs'][..., 0] = -1
        data['active'].fill_(True)
        data['certificate'][..., 0] = .7
        data['certificate'][..., 1] = 99
        cut = constraint(current, 'indicator@search', data)
        other_data = {name: value.clone() for name, value in data.items()}
        other_data['coefficient'].fill_(1)
        other_data['rhs'].zero_()
        other_data['certificate'].fill_(.1)
        other = constraint(context([[0.]], shape=(1,)), 'indicator@other', other_data)
        beta = {cut.name: torch.zeros_like(data['rhs']), other.name: torch.ones_like(data['rhs'])}
        actual = CertifiedScore(identity, (cut, other))(torch.ones(1, 1, device='cuda'), SimpleNamespace(beta=beta))
        torch.testing.assert_close(actual, torch.full_like(actual, .7))

    def test_satisfied_constant_has_no_certificate_floor(self):
        # A zero-right-hand-side constant inequality cannot certify an excluded region.
        current = context([[0.]], shape=(1,))
        data = allocate(torch.zeros(1, 1, device='cuda', dtype=torch.float64), 1, 1)
        data['active'].fill_(True)
        data['certificate'].fill_(99)
        cut = constraint(current, 'indicator@search', data)
        beta = {cut.name: torch.zeros_like(data['rhs'])}
        lower = torch.full((1, 1), -.5, device='cuda', dtype=torch.float64)
        torch.testing.assert_close(CertifiedScore(identity, (cut,))(lower, SimpleNamespace(beta=beta)), lower)

    def test_inactive_boundary_improves_capped_bound(self):
        # An explicit inactive phase removes the spurious active boundary while retaining the cut certificate cap.
        current = context([[1.]], shape=(1,))
        data = allocate(torch.zeros(1, 1, device='cuda', dtype=torch.float64), 1, 1)
        data['node'].zero_()
        data['coefficient'].fill_(-1)
        data['rhs'].fill_(-1)
        data['active'].fill_(True)
        data['certificate'].fill_(.5)
        cut = constraint(current, 'indicator@search', data)
        beta = torch.ones(1, 1, 1, device='cuda', dtype=torch.float64, requires_grad=True)
        terms, fresh = cut.terms(beta)
        self.assertEqual(terms, {})
        raw = HiddenCuts(cut.name, 'indicator', ('a', 'b'), ((1,), (1,)), data)
        old_terms, old = raw.terms(beta)
        _, intercept = propagate(ReLU(), torch.zeros(1, 1, 1, device='cuda', dtype=torch.float64),
                                 (current.bounds['x'],), None, old_terms['a'].coefficient)
        torch.testing.assert_close(old+intercept, torch.zeros_like(old))
        score = CertifiedScore(identity, (cut,))
        certified = score(fresh, SimpleNamespace(beta={cut.name: beta}))
        torch.testing.assert_close(certified, torch.full_like(certified, .5))
        fresh.sum().backward()
        torch.testing.assert_close(beta.grad, torch.ones_like(beta))


def identity(lower, state):
    # Expose the ordinary objective score before the conflict certificate cap.
    return lower
