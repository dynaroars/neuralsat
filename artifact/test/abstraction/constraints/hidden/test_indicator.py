import unittest
from dataclasses import replace
import torch
from neuralsat.settings import DEFAULTS
from neuralsat.abstraction.constraints.hidden.indicator import propagate
from neuralsat.abstraction.constraints.hidden.sparse import HiddenCuts, allocate
from neuralsat.abstraction.operators.activation.relu import ReLU
from neuralsat.abstraction.operators.activation.prelu import PReLU
from neuralsat.abstraction.bounding.intervals.bounds import Bounds
from neuralsat.abstraction.bounding.intervals.propagation import propagate as intervals
from neuralsat.abstraction.bounding.propagation.crown import backward
from neuralsat.abstraction.representation.graph.sequential import from_sequential
from neuralsat.abstraction.representation.state.relaxation import BoundState
from neuralsat.abstraction.representation.wedges.sparse import SparseWedge


class IndicatorTests(unittest.TestCase):
    # Check joint phase envelopes against exact values and independently recorded reference cuts.
    def setUp(self):
        # Require CUDA for all neural arithmetic checks.
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required.')
        self.device = 'cuda'

    def test_planes_cover_zero_sides_and_stable_regions(self):
        # Check random signed coefficients on unstable, stable, and zero-width phase domains.
        generator = torch.Generator(device='cuda').manual_seed(DEFAULTS.test_seed)
        lower = torch.tensor([[-2., -2., 0., 1., -2., 0.]], device='cuda', dtype=torch.float64)
        upper = torch.tensor([[3., -1., 0., 3., 0., 2.]], device='cuda', dtype=torch.float64)
        value = Bounds(lower, upper)
        for operator in (ReLU(), PReLU(-0.3), PReLU(1.4)):
            wedge = torch.randn(1, 41, 6, device='cuda', dtype=torch.float64, generator=generator)
            wedge[:, 0] = 0
            coefficient = torch.randn(wedge.shape, device='cuda', dtype=torch.float64, generator=generator)
            slope = torch.rand(wedge.shape, device='cuda', dtype=torch.float64, generator=generator)
            parents, bias = propagate(operator, wedge, (value,), slope, coefficient)
            for fraction in torch.linspace(0, 1, 31, device='cuda', dtype=torch.float64):
                point = lower+fraction*(upper-lower)
                actual = operator.interval(Bounds(point, point)).lower
                exact = (wedge*actual[:, None]+coefficient*(point[:, None] >= 0)).sum(-1)
                bound = (parents[0]*point[:, None]).sum(-1)+bias
                self.assertTrue(bool((bound <= exact+1e-10).all()))
            point = torch.zeros_like(lower).clamp(lower, upper)
            actual = operator.interval(Bounds(point, point)).lower
            exact = (wedge*actual[:, None]+coefficient*(point[:, None] >= 0)).sum(-1)
            self.assertTrue(bool(((parents[0]*point[:, None]).sum(-1)+bias <= exact+1e-10).all()))

    def test_zero_beta_preserves_bound_and_has_gradient(self):
        # Preserve the original CROWN value while allowing zero-initialized beta to improve it.
        value = Bounds(torch.tensor([[-1.]], device='cuda'), torch.tensor([[2.]], device='cuda'))
        wedge = torch.tensor([[[-3.]]], device='cuda')
        coefficient = torch.zeros_like(wedge, requires_grad=True)
        slope = torch.full_like(wedge, 0.4)
        parents, bias = propagate(ReLU(), wedge, (value,), slope, coefficient)
        expected, intercept = ReLU().backward(wedge, (value,), slope)
        self.assertTrue(torch.equal(parents[0], expected[0]))
        self.assertTrue(torch.equal(bias, intercept))
        (parents[0].sum()+bias.sum()).backward()
        self.assertTrue(bool((coefficient.grad != 0).any()))

    def test_sparse_wedge_matches_dense_indicator_fold(self):
        # Densify only the cut's fold site and preserve its joint phase bound.
        value = Bounds(torch.full((2, 3, 2, 2), -1., device='cuda'), torch.ones(2, 3, 2, 2, device='cuda'))
        wedge = torch.randn(2, 4, 3, 2, 2, device='cuda')
        coefficient = torch.randn_like(wedge)
        left = propagate(ReLU(), wedge, (value,), None, coefficient)
        right = propagate(ReLU(), SparseWedge.from_dense(wedge), (value,), None, coefficient)
        torch.testing.assert_close(left[0][0], right[0][0])
        torch.testing.assert_close(left[1], right[1])

    def test_inactive_nonfinite_rhs_does_not_poison_other_domains(self):
        # Mask unused cut slots before multiplication so inactive infinite floors remain harmless.
        data = allocate(torch.zeros(2, 2, device='cuda'), 1, 3)
        data['rhs'][0] = torch.inf
        data['active'][1, 1] = True
        data['node'][1, 1, 0, 0] = 0
        data['coefficient'][1, 1, 0, 0] = 1
        cut = HiddenCuts('test', 'value', ('relu',), ((1,),), data)
        terms, bias = cut.terms(torch.ones(2, 2, 1, device='cuda'))
        self.assertTrue(bool(torch.isfinite(bias).all()))
        self.assertEqual(float(terms['relu'][0].abs().sum()), 0.)
        self.assertEqual(float(terms['relu'][1, 0].abs().sum()), 0.)

    def test_reference_fixed_beta_single_layer(self):
        # Reproduce the reference's independently recorded -3 to -2 fixed-beta cut improvement.
        model = torch.nn.Sequential(torch.nn.Linear(2, 3), torch.nn.ReLU(), torch.nn.Linear(3, 2)).to(device='cuda', dtype=torch.float64)
        with torch.no_grad():
            model[0].weight.copy_(torch.tensor([[1., 1.], [1., -1.], [1., 0.]], device='cuda'))
            model[0].bias.zero_()
            model[2].weight.copy_(torch.tensor([[0., 0., 1.], [2., 2., 0.]], device='cuda'))
            model[2].bias.zero_()
        graph = from_sequential(model)
        inputs = {'input': Bounds(torch.full((1, 2), -0.5, device='cuda', dtype=torch.float64), torch.full((1, 2), 0.5, device='cuda', dtype=torch.float64))}
        values = intervals(graph, inputs)
        objective = {'2': torch.tensor([[[1., -1.]]], device='cuda', dtype=torch.float64)}
        data = allocate(torch.zeros(1, 1, device='cuda', dtype=torch.float64), 1, 3)
        data['node'][..., :2] = 1
        data['coordinate'][..., 1] = 1
        data['coefficient'][..., :2] = 1
        data['rhs'].fill_(1)
        data['active'].fill_(True)
        cut = HiddenCuts('cut', 'indicator', ('0', '1', '2'), ((3,), (3,), (2,)), data)
        plain = backward(graph, values, objective, BoundState())
        result = backward(graph, values, objective, BoundState(beta={'cut': torch.full((1, 1, 1), 2., device='cuda', dtype=torch.float64)}), (cut,))
        self.assertAlmostEqual(float(plain.lower), -3.)
        self.assertAlmostEqual(float(result.lower), -2.)
