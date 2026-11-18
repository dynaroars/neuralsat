from dataclasses import replace
import unittest
import torch
from torch.utils.checkpoint import checkpoint
from neuralsat.ops.affine import mix
from neuralsat.settings import DEFAULTS
from neuralsat.abstraction.bounding.optimization.policy import scope
from neuralsat.abstraction.bounding.intervals.bounds import Bounds
from neuralsat.abstraction.operators import ReLU
from neuralsat.abstraction.representation.wedges.sparse import SparseWedge
from neuralsat.abstraction.representation.wedges.patch import PatchWedge
from neuralsat.abstraction.representation.wedges.patch.rules import rectifier


class AffineMixTests(unittest.TestCase):
    # Compare scripted affine propagation with portable eager values and all operand gradients.
    def setUp(self):
        # Require CUDA and seed mixed-sign coefficients including explicit zero entries.
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required; CPU fallback prohibited.')
        torch.manual_seed(DEFAULTS.test_seed)

    def operands(self, dtype):
        # Create broadcast slopes and intercepts with deliberately distinct operand precisions.
        coefficient = torch.tensor([[[-1., 0., 2.], [0., -3., 1.]]], device='cuda', dtype=dtype)
        lower = torch.rand(2, 1, 3, device='cuda', dtype=torch.float64)
        upper = torch.rand(1, 2, 1, device='cuda', dtype=dtype)
        low_bias = torch.randn(3, device='cuda', dtype=dtype)
        high_bias = torch.randn(2, 1, 1, device='cuda', dtype=torch.float64)
        return tuple(value.requires_grad_() for value in (coefficient, lower, upper, low_bias, high_bias))

    def test_optional_biases_broadcast_and_precision(self):
        # Preserve every optional intercept combination with broadcast coefficient and plane gradients.
        for dtype in (torch.float32, torch.float64):
            for lower_present, upper_present in ((False, False), (True, False), (False, True), (True, True)):
                for axes in ((), (2,), (0, 2)):
                    operands = list(self.operands(dtype))
                    operands[3] = operands[3] if lower_present else None
                    operands[4] = operands[4] if upper_present else None
                    active = tuple(value for value in operands if value is not None)
                    actual = mix(*operands, axes=axes, implementation='scripted')
                    expected = mix(*operands, axes=axes, implementation='eager')
                    for value, reference in zip(actual, expected):
                        torch.testing.assert_close(value, reference)
                    weights = tuple(torch.randn_like(value) for value in actual)
                    gradients = torch.autograd.grad(sum((value*weight).sum() for value, weight in zip(actual, weights)), active)
                    references = torch.autograd.grad(sum((value*weight).sum() for value, weight in zip(expected, weights)), active)
                    for value, reference in zip(gradients, references):
                        torch.testing.assert_close(value, reference)

    def test_unused_outputs_and_scalar_coefficients(self):
        # Handle missing output gradients and scalar features without fabricating cross-operand gradients.
        for output in (0, 1):
            operands = self.operands(torch.float64)
            actual = mix(*operands, axes=(2,), implementation='scripted')[output]
            expected = mix(*operands, axes=(2,), implementation='eager')[output]
            gradients = torch.autograd.grad(actual.sum(), operands, allow_unused=True)
            references = torch.autograd.grad(expected.sum(), operands, allow_unused=True)
            for value, reference in zip(gradients, references):
                self.assertEqual(value is None, reference is None)
                if value is not None:
                    torch.testing.assert_close(value, reference)
        value = torch.zeros(2, 3, device='cuda', requires_grad=True)
        output, bias = mix(value, value.new_tensor(.3), value.new_tensor(.8), upper_bias=value.new_tensor(2.), implementation='scripted')
        torch.testing.assert_close(torch.autograd.grad((output+bias).sum(), value)[0], torch.full_like(value, .3))

    def test_checkpoint_and_noncontiguous_inputs(self):
        # Preserve scripted gradients when checkpoint recomputes noncontiguous operand layouts.
        original = self.operands(torch.float64)
        operands = tuple(value.transpose(-1, -2) if value.ndim > 1 else value.reshape(1, 3, 1) for value in original)
        actual = checkpoint(mix, *operands, axes=(2,), implementation='scripted', use_reentrant=False)
        expected = mix(*operands, axes=(2,), implementation='eager')
        gradients = torch.autograd.grad(sum(value.sum() for value in actual), operands)
        references = torch.autograd.grad(sum(value.sum() for value in expected), operands)
        for value, reference in zip(gradients, references):
            torch.testing.assert_close(value, reference)

    def test_dense_sparse_and_patch_integration(self):
        # Reuse the selected affine kernel through dense and sparse ReLU rules and padded local patches.
        bounds = Bounds(-torch.ones(1, 1, 2, 2, device='cuda'), torch.full((1, 1, 2, 2), 2., device='cuda'))
        coefficient = torch.tensor([[[[[0., -1.], [2., 0.]]]]], device='cuda', requires_grad=True)
        slope = torch.full_like(coefficient, .3, requires_grad=True)
        results, gradients = [], []
        for implementation in ('eager', 'scripted'):
            with scope(replace(DEFAULTS, affine_mix_implementation=implementation)):
                (dense,), bias = ReLU().backward(coefficient, (bounds,), slope)
                sparse = SparseWedge(coefficient.flatten(2).to_sparse(), (1, 2, 2))
                sparse_result, sparse_bias = sparse.relu(bounds, slope)
                origins = torch.tensor([[[-1, 0]]], device='cuda')
                (patch,), patch_bias = rectifier(ReLU(), PatchWedge(coefficient, origins, (1, 2, 2)), (bounds,), slope)
                result = dense.sum()+bias.sum()+sparse_result.dense().sum()+sparse_bias.sum()+patch.dense().sum()+patch_bias.sum()
                results.append(result)
                gradients.append(torch.autograd.grad(result, (coefficient, slope)))
        torch.testing.assert_close(results[0], results[1])
        for value, reference in zip(*gradients):
            torch.testing.assert_close(value, reference)

    def test_joint_optimization_with_checkpoint(self):
        # Preserve complete optimized certificates when intermediate checkpoints reuse the selected affine backend.
        from neuralsat.abstraction import from_sequential, propagate, optimize
        model = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.ReLU(), torch.nn.Linear(4, 3), torch.nn.ReLU()).cuda().double()
        model.requires_grad_(False)
        graph = from_sequential(model)
        lower = -torch.ones(2, 3, device='cuda', dtype=torch.float64)
        inputs = {graph.inputs[0]: Bounds(lower, -lower)}
        objective = {graph.nodes[-1].name: torch.randn(2, 1, 3, device='cuda', dtype=torch.float64)}
        results = []
        for implementation in ('eager', 'scripted'):
            settings = replace(DEFAULTS, affine_mix_implementation=implementation, slope_dtype='float64',
                               slope_iterations=3, joint_checkpoint=True, intermediate_chunk_size=2)
            results.append(optimize(graph, propagate(graph, inputs), objective, settings=settings, joint_inputs=inputs))
        torch.testing.assert_close(results[0].result.lower, results[1].result.lower)
        for value, reference in zip(results[0].history, results[1].history, strict=True):
            torch.testing.assert_close(value, reference)

    def test_common_output_shape_and_analytic_bias_gradient(self):
        # Count every broadcast output batch before reducing intercepts and returning coefficient gradients.
        for implementation in ('eager', 'scripted'):
            for bias_expands in (False, True):
                coefficient = torch.tensor([[1., 0., -2.], [3., -4., 0.]], device='cuda', requires_grad=True)
                lower_bias = torch.tensor([1., 2., 3.], device='cuda', requires_grad=True)
                slope = torch.ones(4, 1, 3, device='cuda')
                arguments = (coefficient, torch.ones(3, device='cuda'), torch.ones(3, device='cuda'), lower_bias[None, None].expand(4, 1, 3)) if bias_expands else (coefficient[None], slope, slope, lower_bias)
                output, bias = mix(*arguments, axes=(0, 2), implementation=implementation)
                self.assertEqual(output.shape, (4, 2, 3))
                torch.testing.assert_close(bias, coefficient.new_tensor([4., 12.]))
                coefficient_gradient, bias_gradient = torch.autograd.grad(bias.sum(), (coefficient, lower_bias))
                torch.testing.assert_close(coefficient_gradient, coefficient.new_tensor([[4., 8., 0.], [4., 0., 12.]]))
                torch.testing.assert_close(bias_gradient, lower_bias.new_tensor([16., 0., 0.]))

    def test_unused_output_differentiability_and_cross_derivatives(self):
        # Match eager differentiability and positive-only cross derivatives at zero coefficients.
        for implementation in ('eager', 'scripted'):
            coefficient = torch.zeros(1, 2, 3, device='cuda', requires_grad=True)
            lower = torch.full_like(coefficient, .3, requires_grad=True)
            upper = torch.full_like(coefficient, .8, requires_grad=True)
            output, bias = mix(coefficient, lower, upper, axes=(2,), implementation=implementation)
            self.assertFalse(bias.requires_grad)
            slopes = torch.autograd.grad(output.sum(), (lower, upper), create_graph=True)
            torch.testing.assert_close(torch.autograd.grad(slopes[0].sum(), coefficient, retain_graph=True)[0], torch.ones_like(coefficient))
            torch.testing.assert_close(torch.autograd.grad(slopes[1].sum(), coefficient)[0], torch.zeros_like(coefficient))
            fixed = coefficient.detach()
            only_bias = torch.ones_like(fixed, requires_grad=True)
            output, bias = mix(fixed, lower.detach(), upper.detach(), only_bias, axes=(2,), implementation=implementation)
            self.assertFalse(output.requires_grad)
            self.assertTrue(bias.requires_grad)
