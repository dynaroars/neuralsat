from dataclasses import replace
import unittest
import torch
import neuralsat as ns
from neuralsat.settings import DEFAULTS
from neuralsat.common.budget import Budget
from neuralsat.common.discovery import discover
from neuralsat.compiler.verification.clauses import groups
from neuralsat.compiler.verification.packing import pack
from neuralsat.search.leaves import complete


class CompletionTests(unittest.TestCase):
    # Check joint affine feasibility, strict witnesses, and rejection of nonlinear leaf completion.
    def setUp(self):
        # Configure CUDA-only affine propagation without bound optimization.
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required.')
        discover('neuralsat.compiler.lowering.handlers')
        self.settings = replace(DEFAULTS, slope_iterations=0, intermediate_iterations=0)

    def __complete(self, specification):
        # Compile and complete one compatible group using the public symbolic constraints.
        clauses, = list(groups(specification, self.settings, Budget(None)))
        problem, inputs, cache = pack(clauses, self.settings)
        return complete(problem, inputs, cache, self.settings, Budget(None))

    def test_joint_infeasibility(self):
        # Reject two individually feasible output inequalities whose conjunction is infeasible.
        x = ns.Tensor('x', shape=(1, 1))
        model = torch.nn.Sequential(torch.nn.Linear(1, 2)).cuda().double()
        with torch.no_grad():
            model[0].weight.copy_(torch.tensor([[1.], [-1.]], device='cuda'))
            model[0].bias.copy_(torch.tensor([0., 1.], device='cuda'))
        network = ns.Network('linear', inputs={'input': (1, 1)}, outputs={'output': (1, 2)}, source=model)
        resolved, assignment = self.__complete(ns.Specification(ns.In(x, ns.Box(0, 1)), ns.All(network(x) <= 0)))
        self.assertTrue(resolved.all())
        self.assertIsNone(assignment)

    def test_strict_interior_witness(self):
        # Find an interior feasible point and validate all strict exact input and output comparisons.
        x = ns.Tensor('x', shape=(1, 1))
        network = ns.Network('identity', inputs={'input': (1, 1)}, outputs={'output': (1, 1)}, source=torch.nn.Sequential().cuda())
        resolved, assignment = self.__complete(ns.Specification(ns.In(x, ns.Box(0, 1)), ns.All(x > 0), ns.All(network(x) < 1)))
        self.assertTrue(resolved.all())
        self.assertGreater(float(assignment['x']), 0)
        self.assertLess(float(assignment['x']), 1)

    def test_unstable_and_nonlinear_rejected(self):
        # Leave unstable rectifiers and nonaffine operators for ordinary branching and bounding.
        x = ns.Tensor('x', shape=(1, 1))
        network = ns.Network('relu', inputs={'input': (1, 1)}, outputs={'output': (1, 1)}, source=torch.nn.Sequential(torch.nn.ReLU()).cuda())
        for expression in (network(x), x*x):
            resolved, assignment = self.__complete(ns.Specification(ns.In(x, ns.Box(-1, 1)), ns.All(expression < 0)))
            self.assertFalse(resolved.any())
            self.assertIsNone(assignment)

    def test_stable_rectifier(self):
        # Complete a stable lifted rectifier graph without weakening its affine equations.
        x = ns.Tensor('x', shape=(1, 1))
        network = ns.Network('relu', inputs={'input': (1, 1)}, outputs={'output': (1, 1)}, source=torch.nn.Sequential(torch.nn.ReLU()).cuda())
        resolved, assignment = self.__complete(ns.Specification(ns.In(x, ns.Box(1, 2)), ns.All(network(x) <= 1.5)))
        self.assertTrue(resolved.all())
        self.assertLessEqual(float(assignment['x']), 1.5)

    def test_strict_boundary_is_infeasible(self):
        # Prove a strict output inequality impossible when its closed feasible set is only the boundary.
        x = ns.Tensor('x', shape=(1, 1))
        network = ns.Network('identity', inputs={'input': (1, 1)}, outputs={'output': (1, 1)}, source=torch.nn.Sequential().cuda())
        resolved, assignment = self.__complete(ns.Specification(ns.In(x, ns.Box(0, 0)), ns.All(network(x) < 0)))
        self.assertTrue(resolved.all())
        self.assertIsNone(assignment)

    def test_lifted_convolution_equations(self):
        # Preserve a shared convolution's correlation across two contradictory linear output rows.
        x = ns.Tensor('x', shape=(1, 1, 2, 2))
        model = torch.nn.Sequential(torch.nn.Conv2d(1, 1, 1), torch.nn.ReLU(), torch.nn.Flatten(), torch.nn.Linear(4, 2)).cuda().double()
        with torch.no_grad():
            model[0].weight.fill_(1)
            model[0].bias.fill_(3)
            model[3].weight[0].fill_(1)
            model[3].weight[1].fill_(-1)
            model[3].bias.copy_(torch.tensor([-12., 13.], device='cuda'))
        network = ns.Network('conv', inputs={'input': (1, 1, 2, 2)}, outputs={'output': (1, 2)}, source=model)
        resolved, assignment = self.__complete(ns.Specification(ns.In(x, ns.Box(-1, 1)), ns.All(network(x) <= 0)))
        self.assertTrue(resolved.all())
        self.assertIsNone(assignment)

    def test_split_region_witness(self):
        # Restrict a hidden activation leaf and return a witness inside its stored split region.
        from neuralsat.abstraction.bounding.intervals.propagation import propagate
        from neuralsat.abstraction.constraints.affine.splits import initialize
        from neuralsat.search.domains.batch import DomainBatch
        from neuralsat.search.policies.activation import children
        x = ns.Tensor('x', shape=(1, 1))
        model = torch.nn.Sequential(torch.nn.Linear(1, 1), torch.nn.ReLU()).cuda().double()
        with torch.no_grad():
            model[0].weight.fill_(1)
            model[0].bias.fill_(1)
        network = ns.Network('relu', inputs={'input': (1, 1)}, outputs={'output': (1, 1)}, source=model)
        specification = ns.Specification(ns.In(x, ns.Box(-2, 2)), ns.All(network(x) <= .5))
        clauses, = list(groups(specification, self.settings, Budget(None)))
        problem, inputs, cache = pack(clauses, self.settings)
        initialize(inputs, cache, self.settings)
        cache.retain_intervals(propagate(problem.graph, inputs))
        root = DomainBatch.root(inputs, torch.zeros(1, device='cuda', dtype=torch.float64), cache, self.settings)
        names = tuple(dict.fromkeys(name for node in problem.graph.nodes for name in node.operator.branch_inputs(node.parents)))
        ids = torch.zeros(1, device='cuda', dtype=torch.long)
        split = children(root, ids, ids, torch.zeros(1, device='cuda', dtype=torch.float64), names).select(ids)
        resolved, assignment = complete(problem, split.inputs, split.cache, self.settings, Budget(None))
        self.assertTrue(resolved.all())
        self.assertLessEqual(float(assignment['x']), -1)

    def test_coupled_domain_is_preserved(self):
        # Reject an affine leaf whose independently feasible input boxes violate their distance coupling.
        from neuralsat.abstraction.constraints.domains.coupled import CoupledDomain, Coupling
        x, y = ns.Tensor('x', shape=(1,)), ns.Tensor('y', shape=(1,))
        specification = ns.Specification(ns.In(x, ns.Box(.75, 1)), ns.In(y, ns.Box(0, .25)))
        clauses, = list(groups(specification, self.settings, Budget(None)))
        problem, inputs, cache = pack(clauses, self.settings)
        problem.domain = CoupledDomain((Coupling('x', 'y', torch.tensor(.1, device='cuda')),))
        resolved, assignment = complete(problem, inputs, cache, self.settings, Budget(None))
        self.assertTrue(resolved.all())
        self.assertIsNone(assignment)
