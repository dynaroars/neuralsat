from dataclasses import replace
import unittest
import torch
from neuralsat.settings import DEFAULTS
from neuralsat.abstraction import Bounds, from_sequential, propagate, optimize
from neuralsat.abstraction.bounding.providers import JointBounds
from neuralsat.abstraction.bounding.providers.sharing import identical, intersect
from neuralsat.abstraction.constraints.domains.box import BoxDomain
from neuralsat.abstraction.constraints.domains.coupled import CoupledDomain, Coupling


class DistinctDomain(BoxDomain):
    # Represent an unregistered domain whose row semantics must not be presumed interchangeable.
    pass


class JointPublicationTests(unittest.TestCase):
    # Share only completed unconditional interval improvements while keeping optimization rows independent.
    def setUp(self):
        # Build correlated ReLU coordinates with distinct valid intermediate relaxations in two rows.
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required.')
        model = torch.nn.Sequential(torch.nn.Linear(1, 2), torch.nn.ReLU(), torch.nn.Linear(2, 1),
                                    torch.nn.ReLU(), torch.nn.Linear(1, 1)).to(device='cuda', dtype=torch.float64)
        with torch.no_grad():
            model[0].weight.fill_(1)
            model[0].bias.zero_()
            model[2].weight.copy_(torch.tensor([[1., -1.]], device='cuda'))
            model[2].bias.zero_()
            model[4].weight.fill_(1)
            model[4].bias.zero_()
        self.model = model.requires_grad_(False)
        self.graph = from_sequential(self.model)
        lower = -torch.ones(2, 1, device='cuda', dtype=torch.float64)
        self.inputs = {'input': Bounds(lower, -lower)}
        self.settings = replace(DEFAULTS, joint_share_identical=False, joint_publish_identical=True,
                                intermediate_slope_policy='independent', slope_dtype='float64')

    def provider(self, inputs=None, bounds=None, domain=None, settings=None):
        # Initialize row-local intermediate objectives from the requested initial scope.
        inputs = self.inputs if inputs is None else inputs
        bounds = propagate(self.graph, inputs) if bounds is None else bounds
        provider = JointBounds(self.graph, bounds, inputs, self.settings if settings is None else settings, domain, None)
        parameter = provider.objectives['2'][0].state.slope['1']
        with torch.no_grad():
            parameter[0].fill_(.5)
            parameter[1].zero_()
        for value in provider.parameters:
            value.requires_grad_(True)
        return provider, bounds, parameter

    def test_independent_slopes_publish_stronger_shared_bounds(self):
        # Preserve independent relaxed endpoints during optimization and intersect them only on publication.
        provider, bounds, parameter = self.provider()
        self.assertFalse(provider.shared)
        current = provider.evaluate()
        self.assertGreater(float(current['2'].lower[0]), float(current['2'].lower[1]))
        retained = {name: (value.lower.clone(), value.upper.clone()) for name, value in provider.retained.items()}
        saved = parameter.detach().clone()
        provider.publish()
        torch.testing.assert_close(bounds['2'].lower, torch.full_like(bounds['2'].lower, -.5))
        torch.testing.assert_close(bounds['2'].upper, torch.full_like(bounds['2'].upper, .5))
        samples = torch.linspace(-1, 1, 101, device='cuda', dtype=torch.float64)[:, None]
        concrete = self.model[:3](samples)
        self.assertTrue(bool((concrete >= bounds['2'].lower[0]).all()))
        self.assertTrue(bool((concrete <= bounds['2'].upper[0]).all()))
        torch.testing.assert_close(parameter, saved)
        for name, value in provider.retained.items():
            torch.testing.assert_close(value.lower, retained[name][0])
            torch.testing.assert_close(value.upper, retained[name][1])
        bounds['2'].lower[0].fill_(-.25)
        self.assertEqual(float(bounds['2'].lower[1]), -.5)
        self.assertEqual(float(provider.retained['2'].lower[0]), -.5)

    def test_no_cross_row_gradient_exchange(self):
        # A loss using one row cannot update another row's independently allocated intermediate slopes.
        provider, bounds, parameter = self.provider()
        current = provider.evaluate()
        current['2'].lower[0].sum().backward()
        self.assertTrue(bool((parameter.grad[1] == 0).all()))
        gradient = parameter.grad.clone()
        provider.publish()
        torch.testing.assert_close(parameter.grad, gradient)
        self.assertFalse(bounds['2'].lower.requires_grad)

    def test_nonidentical_input_or_intermediate_disables_publication_sharing(self):
        # Any initial interval difference prevents moving row-specific improvements into another domain.
        inputs = {'input': Bounds(self.inputs['input'].lower.clone(), self.inputs['input'].upper.clone())}
        inputs['input'].upper[1] = .75
        provider, _, _ = self.provider(inputs=inputs)
        self.assertFalse(provider.publish_shared)
        unchanged = propagate(self.graph, self.inputs)
        provider, _, _ = self.provider(inputs=inputs, bounds=unchanged)
        self.assertFalse(provider.publish_shared)
        bounds = propagate(self.graph, self.inputs)
        bounds['2'].upper[1] += .25
        provider, _, _ = self.provider(bounds=bounds)
        self.assertFalse(provider.publish_shared)

    def test_unregistered_domain_and_disabled_setting_keep_rows_separate(self):
        # Unknown domain semantics or the ablation switch preserve existing per-row publication.
        for domain, settings in ((DistinctDomain(), self.settings),
                                 (None, replace(self.settings, joint_publish_identical=False))):
            provider, bounds, _ = self.provider(domain=domain, settings=settings)
            self.assertFalse(provider.publish_shared)
            provider.evaluate()
            provider.publish()
            self.assertGreater(float(bounds['2'].lower[0]), float(bounds['2'].lower[1]))

    def test_optimizer_keeps_reported_scores_and_final_slopes(self):
        # Publication sharing must leave the completed optimizer trajectory and retained final objective state unchanged.
        settings = replace(self.settings, slope_iterations=4)
        objective = {'4': torch.tensor([[[1.]], [[-1.]]], device='cuda', dtype=torch.float64)}
        baseline = optimize(self.graph, propagate(self.graph, self.inputs), objective,
                            settings=replace(settings, joint_publish_identical=False), joint_inputs=self.inputs)
        shared = optimize(self.graph, propagate(self.graph, self.inputs), objective,
                          settings=settings, joint_inputs=self.inputs)
        for first, second in zip(baseline.history, shared.history, strict=True):
            torch.testing.assert_close(first, second, rtol=0, atol=0)
        torch.testing.assert_close(baseline.lower, shared.lower, rtol=0, atol=0)
        for name, value in baseline.state.slope.items():
            torch.testing.assert_close(value, shared.state.slope[name], rtol=0, atol=0)

    def test_coupled_domain_shares_only_common_valid_enclosures(self):
        # Batch-invariant input coupling permits sharing valid improvements without changing its feasible set.
        prototype = torch.ones(2, 1, device='cuda', dtype=torch.float64)
        initial = {'x': Bounds(-prototype, prototype), 'z': Bounds(-prototype, prototype)}
        domain = CoupledDomain((Coupling('x', 'z', prototype.new_tensor(.25)),))
        self.assertTrue(identical(initial, domain))
        lower = prototype.new_tensor([[-.5], [-.25]])
        upper = prototype.new_tensor([[.25], [.5]])
        result = intersect({'difference': Bounds(lower, upper)})['difference']
        torch.testing.assert_close(result.lower, torch.full_like(prototype, -.25))
        torch.testing.assert_close(result.upper, torch.full_like(prototype, .25))
        grid = torch.linspace(-1, 1, 17, device='cuda', dtype=torch.float64)
        pairs = torch.cartesian_prod(grid, grid)
        difference = pairs[:, 0]-pairs[:, 1]
        feasible = difference.abs() <= .25
        self.assertTrue(bool((difference[feasible] >= result.lower[0]).all()))
        self.assertTrue(bool((difference[feasible] <= result.upper[0]).all()))

    def test_nonfinite_proposals_do_not_contaminate_other_rows(self):
        # Rejected NaN or infinite cross-row proposals leave every previously finite enclosure unchanged.
        for invalid in (torch.nan, torch.inf):
            lower = torch.tensor([[0.], [invalid]], device='cuda')
            upper = torch.tensor([[1.], [3.]], device='cuda')
            result = intersect({'x': Bounds.from_validated(lower, upper)})['x']
            torch.testing.assert_close(result.lower[0], lower[0])
            torch.testing.assert_close(result.upper[0], upper[0])
            torch.testing.assert_close(result.lower, lower, equal_nan=True)
            torch.testing.assert_close(result.upper, upper)

    def test_crossed_merge_falls_back_without_mutating_sources(self):
        # Numerically inconsistent cross-row intersections retain each original valid enclosure.
        value = Bounds(torch.tensor([[0.], [2.]], device='cuda'), torch.tensor([[1.], [3.]], device='cuda'))
        merged = intersect({'x': value})['x']
        torch.testing.assert_close(merged.lower, value.lower)
        torch.testing.assert_close(merged.upper, value.upper)
        self.assertNotEqual(merged.lower.data_ptr(), value.lower.data_ptr())
