from dataclasses import replace
import unittest
from unittest.mock import patch
import torch
from neuralsat.settings import DEFAULTS
from neuralsat.abstraction import Bounds, backward, from_sequential, optimize, propagate
from neuralsat.abstraction.bounding.providers import JointBounds
from neuralsat.abstraction.bounding.optimization.parameters import initialize


class JointTests(unittest.TestCase):
    # Check joint intermediate optimization, retained certificates, and inherited child intervals.
    def setUp(self):
        # Build a reproducible multilayer nonlinear graph on the testing GPU.
        if not torch.cuda.is_available():
            raise RuntimeError('Joint optimization tests require CUDA.')
        torch.manual_seed(DEFAULTS.test_seed)
        self.settings = replace(DEFAULTS, slope_iterations=12, branch_iterations=2, intermediate_chunk_size=4, joint_share_identical=True)
        self.model = torch.nn.Sequential(torch.nn.Linear(3, 8), torch.nn.ReLU(), torch.nn.Linear(8, 6),
                                         torch.nn.ReLU(), torch.nn.Linear(6, 2)).to(DEFAULTS.device, getattr(torch, DEFAULTS.dtype))
        self.graph = from_sequential(self.model)
        lower = torch.full((2, 3), -1., device=DEFAULTS.device, dtype=getattr(torch, DEFAULTS.dtype))
        self.inputs = {'input': Bounds(lower, -lower)}
        self.objective = {'4': torch.eye(2, device=lower.device, dtype=lower.dtype)[None].expand(2, -1, -1)}

    def test_retention_and_child_inheritance(self):
        # Preserve every historical certificate while publishing tighter intervals for child optimization.
        bounds = propagate(self.graph, self.inputs)
        before = dict(bounds)
        result = optimize(self.graph, bounds, self.objective, settings=self.settings, joint_inputs=self.inputs)
        for previous, current in zip(result.history, result.history[1:]):
            self.assertTrue(bool((current >= previous).all()))
        torch.testing.assert_close(result.result.lower, result.history[-1])
        for name in bounds:
            self.assertTrue(bool((bounds[name].lower >= before[name].lower).all()))
            self.assertTrue(bool((bounds[name].upper <= before[name].upper).all()))
        reconstructed = result.result.intercept + sum(self.inputs[name].minimum(value) for name, value in result.result.input_wedges.items())
        torch.testing.assert_close(reconstructed, result.result.lower)
        child_bounds = dict(bounds)
        child = optimize(self.graph, child_bounds, self.objective, settings=self.settings,
                         warm_state=result.state, joint_inputs=self.inputs)
        replay = backward(self.graph, bounds, self.objective, result.state).lower
        self.assertTrue(bool((child.result.lower >= replay-DEFAULTS.test_tolerance).all()))
        for name in bounds:
            torch.testing.assert_close(child_bounds[name].lower, bounds[name].lower)
            torch.testing.assert_close(child_bounds[name].upper, bounds[name].upper)

    def test_joint_improves_fixed(self):
        # Tighten both output bounds through optimized intermediate relaxations on a multilayer fixture.
        fixed = optimize(self.graph, propagate(self.graph, self.inputs), self.objective, settings=self.settings)
        joint = optimize(self.graph, propagate(self.graph, self.inputs), self.objective,
                         settings=self.settings, joint_inputs=self.inputs)
        self.assertTrue(bool((joint.result.lower > fixed.result.lower+DEFAULTS.test_tolerance).all()))
        settings = replace(self.settings, slope_iterations=0)
        initial = optimize(self.graph, propagate(self.graph, self.inputs), self.objective, settings=settings)
        zero = optimize(self.graph, propagate(self.graph, self.inputs), self.objective,
                        settings=settings, joint_inputs=self.inputs)
        self.assertTrue(bool((zero.result.lower >= initial.result.lower).all()))

    def test_checkpoint_gradient_and_sharing(self):
        # Send output gradients through sparse intermediate objectives and share only identical domains.
        bounds = propagate(self.graph, self.inputs)
        provider = JointBounds(self.graph, bounds, self.inputs, self.settings, None, None)
        self.assertTrue(provider.shared)
        self.assertTrue(provider.parameters)
        for value in provider.parameters:
            value.requires_grad_(True)
        current = provider.evaluate()
        state = initialize(self.graph, current, 2, self.settings)
        backward(self.graph, current, self.objective, state).lower.sum().backward()
        self.assertTrue(any(value.grad is not None and bool(value.grad.abs().sum() > 0) for value in provider.parameters))
        changed = {name: Bounds(value.lower.clone(), value.upper.clone()) for name, value in self.inputs.items()}
        changed['input'].upper[1, 0] = 0.5
        separate = JointBounds(self.graph, propagate(self.graph, changed), changed, self.settings, None, None)
        self.assertFalse(separate.shared)

    def test_intersection_validation_and_gradients(self):
        # Reject nonfinite or reversed proposals without device checks and preserve valid endpoint gradients.
        reference = Bounds(torch.full((1, 6), -2., device=DEFAULTS.device),
                           torch.full((1, 6), 2., device=DEFAULTS.device))
        lower = torch.tensor([[-1., -float('inf'), -1., float('nan'), 1., -3.]],
                             device=DEFAULTS.device, requires_grad=True)
        upper = torch.tensor([[1., 1., float('inf'), 1., -1., 3.]],
                             device=DEFAULTS.device, requires_grad=True)
        provider = object.__new__(JointBounds)
        with patch.object(Bounds, '__post_init__', side_effect=AssertionError('Redundant device validation')):
            result = provider._JointBounds__intersect(reference, lower, upper)
        torch.testing.assert_close(result.lower, lower.new_tensor([[-1., -2., -2., -2., -2., -2.]]))
        torch.testing.assert_close(result.upper, upper.new_tensor([[1., 2., 2., 2., 2., 2.]]))
        (result.lower.sum()+result.upper.sum()).backward()
        expected = lower.new_tensor([[1., 0., 0., 0., 0., 1.]])
        torch.testing.assert_close(lower.grad, expected)
        torch.testing.assert_close(upper.grad, expected)
