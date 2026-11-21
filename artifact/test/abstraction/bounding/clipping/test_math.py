import unittest
import torch
from neuralsat.abstraction.bounding.intervals.bounds import Bounds
from neuralsat.abstraction.bounding.clipping import Halfspaces, ClippedDomain, clip_inputs
from neuralsat.abstraction.bounding.clipping.dual import constrained_minimum
from neuralsat.abstraction.constraints.domains.box import BoxDomain
from neuralsat.abstraction.constraints.domains.coupled import CoupledDomain, Coupling


class ClippingMathTests(unittest.TestCase):
    # Check constrained support and relaxed clipping against analytic feasible regions on CUDA.
    def setUp(self):
        # Require CUDA and retain double precision for the analytic comparisons.
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required.')
        self.device = torch.device('cuda')

    def tensor(self, value):
        # Construct double precision tensors on the selected test GPU.
        return torch.tensor(value, device=self.device, dtype=torch.float64)

    def test_complete_support_tightens_unchanged_box(self):
        # Recover the diagonal halfspace support even though coordinate clipping leaves every endpoint unchanged.
        bounds = {'x': Bounds(self.tensor([[-1., -1.]]), self.tensor([[1., 1.]]))}
        rows = Halfspaces({'x': self.tensor([[[1., 1.]]])}, self.tensor([[0.]]))
        clipped = clip_inputs(bounds, rows, iterations=2, row_chunk=1)
        torch.testing.assert_close(clipped.inputs['x'].lower, bounds['x'].lower)
        torch.testing.assert_close(clipped.inputs['x'].upper, bounds['x'].upper)
        domain = ClippedDomain(BoxDomain(), rows, input_names=tuple(bounds), objective_chunk=1)
        objective = {'x': self.tensor([[[-1., -1.], [1., 0.]]])}
        torch.testing.assert_close(domain.minimum(objective, bounds), self.tensor([[0., -1.]]))

    def test_parallel_sweeps_propagate_between_rows(self):
        # Propagate x <= y and y <= zero into x on the second parallel sweep.
        bounds = {'x': Bounds(self.tensor([[-1., -1.]]), self.tensor([[1., 1.]]))}
        rows = Halfspaces({'x': self.tensor([[[1., -1.], [0., 1.]]])}, self.tensor([[0., 0.]]))
        once = clip_inputs(bounds, rows, iterations=1, row_chunk=1)
        twice = clip_inputs(bounds, rows, iterations=2, row_chunk=1)
        torch.testing.assert_close(once.inputs['x'].upper, self.tensor([[1., 0.]]))
        torch.testing.assert_close(twice.inputs['x'].upper, self.tensor([[0., 0.]]))

    def test_empty_rows_and_zero_width_boxes(self):
        # Preserve a feasible singleton while reporting contradictory constants through a separate mask.
        bounds = {'x': Bounds(self.tensor([[0.], [0.]]), self.tensor([[0.], [1.]]))}
        rows = Halfspaces({'x': self.tensor([[[0.]], [[0.]]])}, self.tensor([[0.], [1.]]))
        result = clip_inputs(bounds, rows, iterations=2, row_chunk=1)
        self.assertEqual(result.infeasible.tolist(), [False, True])
        self.assertTrue(bool((result.inputs['x'].lower <= result.inputs['x'].upper).all()))
        self.assertTrue(bool(torch.isfinite(result.inputs['x'].upper).all()))

    def test_split_directions_and_named_scalar_roots(self):
        # Clip opposite affine phase conditions over scalar roots without mixing batch rows.
        bounds = {'x': Bounds(self.tensor([-2., -2.]), self.tensor([2., 2.])),
                  'y': Bounds(self.tensor([0., 0.]), self.tensor([0., 0.]))}
        rows = Halfspaces({'x': self.tensor([[2.], [-2.]])}, self.tensor([[1.], [-1.]]))
        result = clip_inputs(bounds, rows, iterations=1, row_chunk=1)
        torch.testing.assert_close(result.inputs['x'].lower, self.tensor([-2., -.5]))
        torch.testing.assert_close(result.inputs['x'].upper, self.tensor([-.5, 2.]))
        domain = ClippedDomain(BoxDomain(), rows, input_names=tuple(bounds), objective_chunk=1)
        torch.testing.assert_close(domain.minimum({'x': self.tensor([[-1.], [1.]])}, bounds),
                                   self.tensor([[.5], [-.5]]))

    def test_coupled_support_is_preserved(self):
        # Retain the stronger exact distance-strip support when the clipping dual uses a box relaxation.
        bounds = {name: Bounds(self.tensor([[-1.]]), self.tensor([[1.]])) for name in ('x', 'y')}
        base = CoupledDomain((Coupling('x', 'y', self.tensor(0.)),))
        rows = Halfspaces({'x': self.tensor([[[1.]]]), 'y': self.tensor([[[1.]]])}, self.tensor([[-1.]]))
        domain = ClippedDomain(base, rows, input_names=tuple(bounds), objective_chunk=1)
        objective = {'x': self.tensor([[[1.]]]), 'y': self.tensor([[[-1.]]])}
        torch.testing.assert_close(domain.minimum(objective, bounds), self.tensor([[0.]]))

    def test_coordinate_dual_matches_all_breakpoint_candidates(self):
        # Match exhaustive finite breakpoint evaluation for batched single-constraint support problems.
        generator = torch.Generator(device=self.device).manual_seed(42)
        objective = torch.randn(5, 7, 4, device=self.device, dtype=torch.float64, generator=generator)
        coefficient = torch.randn(5, 1, 4, device=self.device, dtype=torch.float64, generator=generator)
        coefficient[0, 0, 0] = 0
        lower, upper = -torch.ones(5, 4, device=self.device), torch.ones(5, 4, device=self.device)
        bias = self.tensor([[0.], [-.4], [.1], [0.], [-.5]])
        safe = torch.where(coefficient != 0, coefficient, torch.ones_like(coefficient))
        candidates = (-objective/safe).clamp(min=0)
        candidates = torch.cat((torch.zeros_like(candidates[:, :, :1]), candidates), dim=-1)
        q = objective[:, :, None]+candidates[:, :, :, None]*coefficient[:, :, None]
        expected = (-q.abs().sum(-1)+candidates*bias[:, :, None]).amax(-1)
        actual = constrained_minimum(objective, coefficient, bias, lower, upper)
        torch.testing.assert_close(actual, expected)

    def test_dual_evaluation_retains_objective_gradients(self):
        # Differentiate the selected dual without differentiating its discrete breakpoint selection.
        bounds = {'x': Bounds(self.tensor([[-1., -1.]]), self.tensor([[1., 1.]]))}
        rows = Halfspaces({'x': self.tensor([[[1., 1.]]])}, self.tensor([[0.]]))
        objective = self.tensor([[[-1., -.7]]]).requires_grad_()
        ClippedDomain(BoxDomain(), rows, input_names=tuple(bounds), objective_chunk=1).minimum({'x': objective}, bounds).sum().backward()
        self.assertTrue(bool(torch.isfinite(objective.grad).all()))
        self.assertGreater(float(objective.grad.abs().sum()), 0.)

    def test_empty_constraint_set_matches_base_domain(self):
        # Keep ordinary box support and endpoints unchanged when no clipping rows exist.
        bounds = {'x': Bounds(self.tensor([[-1.]]), self.tensor([[1.]]))}
        rows = Halfspaces({'x': self.tensor([]).reshape(1, 0, 1)}, self.tensor([]).reshape(1, 0))
        result = clip_inputs(bounds, rows, iterations=1, row_chunk=1)
        self.assertFalse(bool(result.infeasible.any()))
        objective = {'x': self.tensor([[[2.]]])}
        torch.testing.assert_close(ClippedDomain(BoxDomain(), rows, input_names=tuple(bounds), objective_chunk=1).minimum(objective, bounds),
                                   self.tensor([[-2.]]))

    def test_full_graph_bounds_exclude_intermediate_nodes(self):
        # Ignore intermediate graph intervals when flattening the named input support domain.
        inputs = {'x': Bounds(self.tensor([[-1., -1.]]), self.tensor([[1., 1.]]))}
        bounds = dict(inputs, hidden=Bounds(self.tensor([[4., 5., 6.]]), self.tensor([[7., 8., 9.]])))
        rows = Halfspaces({'x': self.tensor([[[1., 1.]]])}, self.tensor([[0.]]))
        domain = ClippedDomain(BoxDomain(), rows, input_names=tuple(inputs), objective_chunk=1)
        objective = {'x': self.tensor([[[-1., -1.]]])}
        torch.testing.assert_close(domain.minimum(objective, bounds), self.tensor([[0.]]))
