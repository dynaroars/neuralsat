from dataclasses import replace
import unittest
from unittest.mock import patch
import torch
import neuralsat as ns
from neuralsat.settings import DEFAULTS
from neuralsat.abstraction.bounding.clipping import Halfspaces, clip_inputs
from neuralsat.abstraction.bounding.intervals.bounds import Bounds
from neuralsat.abstraction.bounding.mining.pool import ConflictPool


class ClippingCertificateScopeTests(unittest.TestCase):
    # Prevent output-restricted certificates from entering the root-scoped learned-clause pool.
    def setUp(self):
        # Construct a two-output identity network whose diagonal constraints leave the input box unchanged.
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required.')
        model = torch.nn.Sequential(torch.nn.Linear(2, 2)).double().cuda()
        with torch.no_grad():
            model[0].weight.copy_(torch.eye(2, device='cuda'))
            model[0].bias.zero_()
        self.network = ns.Network('identity', inputs={'x': (1, 2)}, outputs={'scores': (1, 2)}, source=model)
        self.settings = replace(DEFAULTS, clipping='complete', clipping_outputs=True, clipping_chunk_size=2,
                                hidden_mining='certified', slope_iterations=0, search_splits=2)

    def solver(self, settings):
        # Encode contradictory diagonal predicates without an initial midpoint witness.
        x = ns.Tensor('x', shape=(1, 2))
        scores = self.network(x)
        diagonal = scores[0, 0]+scores[0, 1]
        solver = ns.Solver(settings=settings)
        solver.add(ns.In(x, ns.Box(-1., 1.)), diagonal < 0., diagonal >= 0.)
        return solver

    def test_unchanged_box_does_not_make_output_certificates_global(self):
        # Skip clause sharing when complete output clipping restricts a diagonal but no input endpoint.
        lower = -torch.ones(1, 2, device='cuda', dtype=torch.float64)
        upper = -lower
        matrix = torch.tensor([[[1., 1.], [-1., -1.]]], device='cuda', dtype=torch.float64)
        rows = Halfspaces({'x': matrix}, torch.zeros(1, 2, device='cuda', dtype=torch.float64))
        clipped = clip_inputs({'x': Bounds(lower, upper)}, rows, iterations=2, row_chunk=1)
        torch.testing.assert_close(clipped.inputs['x'].lower, lower)
        torch.testing.assert_close(clipped.inputs['x'].upper, upper)
        with patch.object(ConflictPool, 'observe', autospec=True) as observer:
            self.assertEqual(self.solver(self.settings).check(), 'unsat')
        observer.assert_not_called()

    def test_full_domain_certificates_still_reach_observer(self):
        # Keep ordinary clause-observation behavior enabled when no output region was removed.
        settings = replace(self.settings, clipping_outputs=False)
        with patch.object(ConflictPool, 'observe', autospec=True) as observer:
            self.assertEqual(self.solver(settings).check(), 'unsat')
        self.assertGreater(observer.call_count, 0)
