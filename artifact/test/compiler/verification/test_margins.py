from dataclasses import replace
from fractions import Fraction
import unittest
import torch
import neuralsat as ns
from neuralsat.common.budget import Budget
from neuralsat.common.discovery import discover
from neuralsat.compiler.verification.affine import Extractor
from neuralsat.compiler.verification.clauses import groups
from neuralsat.compiler.verification.packing import pack
from neuralsat.abstraction.representation.state.cache import BoundCache
from neuralsat.settings import DEFAULTS


class MarginTests(unittest.TestCase):
    # Check exact objective extraction and independent-case alignment through batched bound evaluation.
    def setUp(self):
        # Configure deterministic GPU bounds without gradient optimization for direct comparisons.
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required.')
        discover('neuralsat.compiler.lowering.handlers')
        self.settings = replace(DEFAULTS, slope_iterations=0, branch_iterations=0, intermediate_iterations=0)

    def test_exact_cancellation_and_temporary_identity(self):
        # Preserve rational cancellation and prevent recycled Python identities from reusing stale forms.
        from neuralsat.language.core.expression import constant
        extractor = Extractor()
        for value in range(1000):
            self.assertEqual(extractor(constant(value)).cells[0].offset, value)
        x = ns.Tensor('x', shape=())
        form = extractor(ns.Literal('0.1')*x+ns.Literal('0.2')*x-ns.Literal('0.3')*x)
        self.assertEqual(form.cells[0].terms, {})
        self.assertEqual(extractor(x/3).cells[0].terms[id(x), 0], Fraction(1, 3))
        undefined = extractor(0*(1/x))
        self.assertTrue(undefined.dependencies)

    def test_lowered_aliases_cancel_before_rounding(self):
        # Merge input and identity-network aliases into exactly zero packed coefficients.
        x = ns.Tensor('x', shape=(1,))
        network = ns.Network('identity', inputs={'input': (1,)}, outputs={'output': (1,)}, source=torch.nn.Sequential().cuda())
        specification = ns.Specification(ns.In(x, ns.Box(1, 3)), ns.All(network(x)-x >= 0))
        clauses, = list(groups(specification, self.settings, Budget(None)))
        problem, inputs, cache = pack(clauses, self.settings)
        for key, value in cache.tensors.items():
            if key[0] in ('coefficient', 'coefficient_error'):
                self.assertEqual(float(value.abs().sum()), 0.)
        _, _, possible, lower = problem.bound(inputs, self.settings, Budget(None), cache)
        self.assertTrue(possible.all())
        self.assertEqual(float(lower[0]), 0.)

    def test_batched_and_independent_rows_match_after_permutation(self):
        # Preserve different conjunction sizes, exact thresholds, equality rows, and strictness under reordering.
        x = ns.Tensor('x', shape=(1, 2))
        model = torch.nn.Sequential(torch.nn.Linear(2, 2, bias=False)).cuda().double()
        with torch.no_grad():
            model[0].weight.copy_(torch.tensor([[1., 2.], [-2., 1.]], device='cuda'))
        network = ns.Network('linear', inputs={'input': (1, 2)}, outputs={'output': (1, 2)}, source=model)
        scores = network(x)
        specification = ns.Specification(ns.In(x, ns.Box(-1, 1)),
            ns.Or(ns.And(scores[0, 0] >= ns.Literal('0.25'), scores[0, 1] < ns.Literal('-0.1')),
                  scores[0, 0] <= ns.Literal('-0.75'), scores[0, 1] == ns.Literal('0.5')))
        clauses, = list(groups(specification, self.settings, Budget(None)))
        self.assertEqual(len(clauses), 3)
        problem, inputs, cache = pack(clauses, self.settings)
        indices = torch.tensor([2, 0, 1, 0], device='cuda')
        selected = BoundCache({key: value.index_select(0, indices) for key, value in cache.tensors.items()})
        selected_inputs = {name: value.select(indices) for name, value in inputs.items()}
        problem.bound(selected_inputs, self.settings, Budget(None), selected)
        for row, identity in enumerate(indices.tolist()):
            independent, own_inputs, own_cache = pack([clauses[identity]], self.settings)
            independent.bound(own_inputs, self.settings, Budget(None), own_cache)
            count = len(clauses[identity].rows)
            torch.testing.assert_close(selected.tensors['margins',][row, :count], own_cache.tensors['margins',][0, :count])

    def test_normalized_joint_margin_and_padding(self):
        # Bound min max(x,1-x) by one half without allowing padded constraints to inflate it.
        from neuralsat.abstraction.constraints.affine.score import PredicateScore
        from neuralsat.abstraction.representation.state.relaxation import BoundState
        x = ns.Tensor('x', shape=(1, 1))
        model = torch.nn.Sequential(torch.nn.Linear(1, 2)).cuda().double()
        with torch.no_grad():
            model[0].weight.copy_(torch.tensor([[1.], [-1.]], device='cuda'))
            model[0].bias.copy_(torch.tensor([0., 1.], device='cuda'))
        network = ns.Network('opposed', inputs={'input': (1, 1)}, outputs={'output': (1, 2)}, source=model)
        output = network(x)
        specification = ns.Specification(ns.In(x, ns.Box(0, 1)), ns.All(output <= 0))
        clauses, = list(groups(specification, self.settings, Budget(None)))
        problem, inputs, cache = pack(clauses, self.settings)
        cache.tensors['optimized', ('verification',)] = torch.ones((1, 1), device='cuda', dtype=torch.float64)
        cache.tensors['beta', ('verification',), '__predicates'] = torch.tensor([[[0., 1.], [1., 0.]]], device='cuda', dtype=torch.float64)
        _, _, possible, lower = problem.bound(inputs, self.settings, Budget(None), cache)
        self.assertFalse(possible.any())
        torch.testing.assert_close(lower, torch.tensor([.5], device='cuda', dtype=torch.float64))
        active = torch.tensor([[True, False]], device='cuda')
        raw = torch.tensor([[-1., 0.]], device='cuda', dtype=torch.float64)
        score = PredicateScore(torch.zeros_like(raw), active, 'goals')
        state = BoundState(beta={'goals': torch.tensor([[[0., 100.], [0., 0.]]], device='cuda', dtype=torch.float64)})
        self.assertEqual(float(score(raw, state)[0, 0]), -1.)

    def test_self_predicate_multipliers_are_redundant(self):
        # Remove self and padded multipliers consistently from affine terms and score normalization.
        from neuralsat.abstraction.constraints.affine.predicates import PredicateConstraint
        from neuralsat.abstraction.constraints.affine.score import PredicateScore
        from neuralsat.abstraction.representation.state.relaxation import BoundState
        active = torch.tensor([[True, True, False]], device='cuda')
        coefficients = torch.eye(3, device='cuda', dtype=torch.float64)[None]
        constraint = PredicateConstraint('goals', {'x': coefficients}, coefficients.new_zeros(1, 3), active)
        beta = coefficients.new_tensor([[[7., 2., 100.], [3., 9., 100.], [0., 0., 100.]]]).requires_grad_()
        terms, _ = constraint.terms(beta)
        expected = coefficients.new_tensor([[[0., 2., 0.], [3., 0., 0.], [0., 0., 0.]]])
        torch.testing.assert_close(terms['x'], expected)
        score = PredicateScore(coefficients.new_zeros(1, 3), active, 'goals')
        torch.testing.assert_close(score.denominator(BoundState(beta={'goals': beta})), coefficients.new_tensor([[3., 4., 1.]]))
        terms['x'].sum().backward()
        torch.testing.assert_close(beta.grad.diagonal(dim1=1, dim2=2), coefficients.new_zeros(1, 3))
        self.assertFalse(bool(beta.grad[:, :, 2].any()))

    def test_predicate_stopping_masks_cases_and_respects_strict_rows(self):
        # Stop only after every case has a valid exclusion while ignoring padding and solved-case gradients.
        from neuralsat.abstraction.bounding.problems.predicate_target import PredicateTarget
        active = torch.tensor([[True, False], [True, True]], device='cuda')
        strict = torch.tensor([[False, True], [True, False]], device='cuda')
        baseline = torch.full((2, 2), -torch.inf, device='cuda')
        target = PredicateTarget(active, strict, baseline)
        lower = torch.tensor([[0., 10.], [0., -2.]], device='cuda')
        self.assertFalse(target(lower))
        self.assertEqual(target.active(lower).tolist(), [[True, False], [False, False]])
        lower[0, 0] = .1
        self.assertTrue(target(lower))
        self.assertFalse(target.active(lower).any())
