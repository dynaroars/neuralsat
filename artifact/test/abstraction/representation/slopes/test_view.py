import unittest
import torch
from neuralsat.settings import DEFAULTS
from neuralsat.abstraction.representation.slopes.view import SlopeView, materialize
from neuralsat.abstraction.bounding.intervals.bounds import Bounds
from neuralsat.abstraction.representation.state.relaxation import BoundState
from neuralsat.abstraction.operators import ReLU, Pow2
from neuralsat.abstraction.operators.batch import BatchLift
from neuralsat.abstraction.representation.wedges.patch import PatchWedge, coordinates
from neuralsat.abstraction.representation.wedges.dispatch import propagate
from neuralsat.abstraction.representation.wedges.state import dense
from neuralsat.abstraction.representation.wedges.sparse import SparseWedge


class SlopeViewTests(unittest.TestCase):
    # Compare lazy shared-row gradients with explicit expansion across local and fallback propagation.
    def setUp(self):
        # Require CUDA and initialize repeatable nontrivial interval and parameter fixtures.
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required; CPU fallback prohibited.')
        torch.manual_seed(DEFAULTS.test_seed)

    def test_local_gather_repeated_rows_and_padding(self):
        # Accumulate repeated shared rows at clipped patch coordinates without expanding the full bank.
        lower = -torch.rand(2, 2, 6, 6, device='cuda', dtype=torch.float64)
        bounds = Bounds(lower, torch.rand_like(lower)+.1)
        coefficients = torch.randn(2, 4, 2, 3, 3, device='cuda', dtype=torch.float64, requires_grad=True)
        origins = torch.tensor([[[-1, -1], [4, 4], [1, 2], [2, 1]]], device='cuda').expand(2, -1, -1)
        wedge = PatchWedge(coefficients, origins, (2, 6, 6))
        bank = torch.rand(2, 2, 2, 6, 6, device='cuda', dtype=torch.float64, requires_grad=True)
        view = SlopeView(bank, torch.tensor([1, 0, 1, 1], device='cuda'))
        self.__compare(ReLU(), wedge, bounds, view, (bank, coefficients))
        selected = BoundState({'r': view}).detached().select(torch.tensor([1, 0, 1], device='cuda'))
        torch.testing.assert_close(materialize(selected.slope['r']), materialize(view).detach()[[1, 0, 1]])

    def test_lifted_samples_keep_bank_rows_independent(self):
        # Fold model samples into the compact bank and retain direct gradients to their original sample axes.
        lower = -torch.rand(2, 3, 2, 6, 6, device='cuda', dtype=torch.float64)
        bounds = Bounds(lower, torch.rand_like(lower)+.1)
        wedge = coordinates(bounds, torch.tensor([0, 71, 143], device='cuda'))
        bank = torch.rand(2, 2, 3, 2, 6, 6, device='cuda', dtype=torch.float64, requires_grad=True)
        view = SlopeView(bank, torch.tensor([0, 1, 0, 1, 1, 0], device='cuda'))
        self.__compare(BatchLift(ReLU()), wedge, bounds, view, (bank,))

    def test_dense_sparse_and_unregistered_patch_fallback(self):
        # Materialize only at generic tensor-based operator boundaries without changing their results.
        lower = -torch.ones(2, 2, 6, 6, device='cuda', dtype=torch.float64)
        bounds = Bounds(lower, lower+3)
        patch = coordinates(bounds, torch.tensor([0, 50], device='cuda'))
        bank = torch.rand(2, 2, 2, 6, 6, device='cuda', dtype=torch.float64, requires_grad=True)
        view = SlopeView(bank, torch.tensor([0, 1, 0, 1], device='cuda'))
        for wedge in (patch.dense(), SparseWedge.from_dense(patch.dense()), patch):
            self.__compare(Pow2(), wedge, bounds, view, (bank,))

    def __compare(self, operator, wedge, bounds, view, parameters):
        # Compare affine coefficients, intercepts, and leaf gradients with the established dense implementation.
        (actual,), bias = propagate(wedge, operator, (bounds,), view)
        (expected,), expected_bias = operator.backward(dense(wedge), (bounds,), materialize(view))
        torch.testing.assert_close(dense(actual), expected)
        torch.testing.assert_close(bias, expected_bias)
        gradients = torch.autograd.grad(dense(actual).square().sum()+bias.sum(), parameters, retain_graph=True)
        references = torch.autograd.grad(expected.square().sum()+expected_bias.sum(), parameters, retain_graph=True)
        for value, reference in zip(gradients, references, strict=True):
            torch.testing.assert_close(value, reference)
