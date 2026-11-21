from dataclasses import replace
import unittest
import torch
import neuralsat as ns
from neuralsat.settings import DEFAULTS
from neuralsat.common.budget import Budget
from neuralsat.common.discovery import discover
from neuralsat.compiler.verification.clauses import groups
from neuralsat.compiler.verification.packing import pack
from neuralsat.abstraction.bounding.problems.feasibility import FeasibilityBound
from neuralsat.abstraction.bounding.intervals.bounds import Bounds
from neuralsat.abstraction.representation.graph.structure import Graph
from neuralsat.abstraction.constraints.domains.box import BoxDomain


class WitnessSelectionTests(unittest.TestCase):
    # Preserve original validator semantics while selecting lightweight input and case rows.
    def setUp(self):
        # Use real point propagation and exact predicate checks on GPU.
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required.')
        discover('neuralsat.compiler.lowering.handlers')

    def test_affine_case_identity_follows_selected_row(self):
        # Equal midpoint values can fail one clause and satisfy another without sharing rejection state.
        x = ns.Tensor('x', shape=(1, 1))
        model = torch.nn.Sequential(torch.nn.Linear(1, 1, bias=False)).cuda().double()
        with torch.no_grad():
            model[0].weight.fill_(1.)
        network = ns.Network('identity', inputs={'input': (1, 1)}, outputs={'output': (1, 1)}, source=model)
        output = network(x)
        specification = ns.Specification(ns.In(x, ns.Box(0, 1)), ns.Or(ns.All(output > .75), ns.All(output < .75)))
        clauses, = list(groups(specification, DEFAULTS, Budget(None)))
        problem, inputs, cache = pack(clauses, DEFAULTS)
        self.assertEqual(len(clauses), 2)
        torch.testing.assert_close(inputs['x'].lower, torch.zeros((2, 1, 1), device='cuda', dtype=inputs['x'].lower.dtype))
        torch.testing.assert_close(inputs['x'].upper, torch.ones((2, 1, 1), device='cuda', dtype=inputs['x'].upper.dtype))
        results = [problem.witness(inputs, cache, torch.tensor([index], device='cuda')) for index in range(2)]
        self.assertIsNone(results[0])
        self.assertIsNotNone(results[1])
        torch.testing.assert_close(results[1]['x'], inputs['x'].lower[1]+.5)
        self.assertIsNotNone(problem.witness(inputs, cache, torch.tensor([1, 0], device='cuda')))

    def test_feasibility_point_selection(self):
        # Unselected successful rows cannot leak into the selected midpoint validation result.
        value = torch.tensor([[.5], [-.5]], device='cuda', dtype=torch.float64)
        problem = FeasibilityBound(Graph(('x',), ()), (('x', '<'),), (), BoxDomain())
        inputs = {'x': Bounds(value, value)}
        self.assertIsNone(problem.witness(inputs, indices=torch.tensor([0], device='cuda')))
        assignment = problem.witness(inputs, indices=torch.tensor([1], device='cuda'))
        self.assertLess(float(assignment['x'][0]), 0.)

    def test_public_solver_preserves_changed_midpoint_witness(self):
        # Activation and input search still return an original-specification witness with caching enabled.
        network = ns.Network('relu', inputs={'input': (1, 1)}, outputs={'scores': (1, 1)},
                             source=torch.nn.Sequential(torch.nn.ReLU()).cuda())
        x = ns.Tensor('x', shape=(1, 1))
        settings = replace(DEFAULTS, slope_iterations=3, branch_iterations=5, search_splits=64)
        solver = ns.Solver(timeout=20, settings=settings)
        solver.add(ns.In(x, ns.Box(-1, 1)), ns.All(network(x) > .75))
        self.assertEqual(solver.check(), 'sat')
        self.assertGreater(solver.model()['x'].item(), .75)
