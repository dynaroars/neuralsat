from dataclasses import replace
import unittest
import torch
from artifact.support.joint import fixture
from neuralsat.abstraction.bounding.joint.graph import LiftedGraph
from neuralsat.abstraction.bounding.joint.domains import contribute
from neuralsat.abstraction.bounding.joint.dual import assemble, support
from neuralsat.abstraction.bounding.joint.parameters import initialize
from neuralsat.abstraction.bounding.intervals.bounds import Bounds
from neuralsat.abstraction.bounding.intervals.propagation import propagate
from neuralsat.abstraction.representation.state.cache import BoundCache
from neuralsat.abstraction.representation.graph.structure import Graph, Node
from neuralsat.abstraction.operators import Sum


class JointFormTests(unittest.TestCase):
    # Validate all joint constraint families on actual executions and compare the assembled dual with direct algebra.
    def setUp(self):
        # Use a paired ReLU classifier with independently computed concrete activations.
        _, _, self.problem, self.values, _, self.settings = fixture()
        self.builder = LiftedGraph(self.problem.graph, self.values, self.settings)
        contribute(self.problem.domain, self.builder)

    def test_constraints_hold_on_concrete_paired_executions(self):
        # Check equality residuals and every inequality family on a grid of feasible coupled inputs.
        value = self.values['x'].lower
        x = torch.linspace(-1, 1, 101, device=value.device, dtype=value.dtype).reshape(-1, 1, 1)
        y = (x+.2).clamp(-1, 1)
        actual = propagate(self.problem.graph, {'x': Bounds(x, x), 'y': Bounds(y, y)})
        coordinates = []
        for name in self.builder.names:
            form = self.builder.forms[name]
            radius = form.weight.abs().sum(-1)
            point = actual[name].lower.unsqueeze(-1).flatten(1)
            coordinates.append((point-form.bias)/torch.where(radius > 0, radius, 1.))
        points = torch.cat(coordinates, -1)
        self.assertTrue((points.abs() <= 1+self.settings.test_tolerance).all())
        for form, equality in zip(self.builder.bank.packed(), (True, False), strict=True):
            values = ((points @ form.left[0].T)*(points @ form.right[0].T)
                      +points @ form.affine.weight[0].T+form.affine.bias)
            if equality:
                torch.testing.assert_close(values, torch.zeros_like(values), atol=self.settings.test_tolerance, rtol=0)
            else:
                self.assertGreaterEqual(values.min().item(), -self.settings.test_tolerance)
        self.assertEqual({family for family, _, _ in self.builder.bank.families}, set(self.settings.joint_families))

    def test_all_families_enter_the_same_lagrangian(self):
        # Compare one jointly assembled polynomial with direct weighted constraint evaluation at arbitrary coordinates.
        objective = self.builder.forms[self.problem.output]
        equalities, inequalities = self.builder.bank.packed()
        parameters = initialize(objective, equalities, inequalities, self.problem.constraints,
                                BoundCache(), self.problem.output, self.settings)
        with torch.no_grad():
            for value in parameters.values():
                value.uniform_(.01, .1)
            parameters['equal'].sub_(.05)
        matrix, linear, bias = assemble(self.builder, objective, equalities, inequalities, self.problem.constraints, parameters)
        point = objective.weight.new_full(objective.weight.shape, .3)
        actual = bias+(linear*point).sum(-1)+torch.einsum('bqi,bqij,bqj->bq', point, matrix, point)
        expected = objective.bias+(objective.weight*point).sum(-1)
        for form, weights in ((equalities, parameters['equal']), (inequalities, parameters['unequal'])):
            values = ((point @ form.left.transpose(-1, -2))*(point @ form.right.transpose(-1, -2))
                      +point @ form.affine.weight.transpose(-1, -2)+form.affine.bias[:, None])
            expected += (weights*values).sum(-1)
        for condition in self.problem.constraints:
            terms, offset = condition.terms(parameters['condition', condition.name])
            expected -= offset
            for name, coefficients in terms.items():
                form = self.builder.forms[name]
                values = point @ form.weight.transpose(-1, -2)+form.bias[:, None]
                expected -= (coefficients.unsqueeze(-1).flatten(2)*values).sum(-1)
        torch.testing.assert_close(actual, expected)
        bound = support(matrix, linear, bias, parameters['box'], parameters['residual'], self.settings)
        bound.sum().backward()
        self.assertGreater(parameters['equal'].grad.abs().sum().item(), 0)
        self.assertGreater(parameters['unequal'].grad.abs().sum().item(), 0)

    def test_repeated_parents_are_accumulated(self):
        # Preserve exact Add(x,x) semantics when eliminating a shared graph parent.
        bounds = self.values['x']
        graph = Graph(('x',), (Node('twice', Sum(), ('x', 'x')),))
        values = propagate(graph, {'x': bounds})
        builder = LiftedGraph(graph, values, self.settings)
        torch.testing.assert_close(builder.forms['twice'].weight, 2*builder.forms['x'].weight)

    def test_active_curvature_shift_has_a_gradient(self):
        # Differentiate the support value through an active positive-definiteness shift.
        scale = torch.tensor(1., device='cuda', dtype=torch.float64, requires_grad=True)
        matrix = scale*torch.tensor([[-1., 2.], [2., -1.]], device='cuda', dtype=torch.float64).reshape(1, 1, 2, 2)
        zero = matrix.new_zeros(1, 1, 2)
        bound = support(matrix, zero, zero[..., 0], zero, zero, self.settings)
        self.assertLess(bound.item(), 4)
        self.assertAlmostEqual(torch.autograd.grad(bound.sum(), scale)[0].item(), 2.)

    def test_polynomial_support_accounts_for_cancellation(self):
        # Keep a nonzero real box supremum when floating-point summation loses a small affine term.
        linear = torch.tensor([[[2**53, 1.]]], device='cuda', dtype=torch.float64)
        matrix = linear.new_zeros(1, 1, 2, 2)
        bias = linear.new_full((1, 1), -2**53)
        box = torch.full_like(linear, torch.inf)
        result = support(matrix, linear, bias, box, torch.zeros_like(linear), self.settings)
        self.assertGreaterEqual(result.item(), 1)
        for invalid in (-1., float('inf'), float('nan')):
            with self.assertRaises(ValueError):
                replace(self.settings, sector_roundoff=invalid)

    def test_optional_cache_rows_do_not_replace_cold_initialization(self):
        # Ignore zero-filled optional multiplier rows whose domain has no joint warm-start marker.
        objective = self.builder.forms[self.problem.output]
        equalities, inequalities = self.builder.bank.packed()
        cache = BoundCache({('beta', ('joint', self.problem.output), 'box'): torch.zeros_like(objective.weight),
                            ('optimized', ('joint', self.problem.output)): objective.bias.new_zeros(1, 1)})
        parameters = initialize(objective, equalities, inequalities, self.problem.constraints,
                                cache, self.problem.output, self.settings)
        torch.testing.assert_close(parameters['box'], objective.weight.abs()/2)
