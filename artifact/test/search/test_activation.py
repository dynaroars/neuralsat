from dataclasses import replace
import unittest
from unittest.mock import patch
import torch
from neuralsat.settings import DEFAULTS
from neuralsat.abstraction import from_sequential
from neuralsat.abstraction.bounding.intervals.bounds import Bounds
from neuralsat.abstraction.representation.state.cache import BoundCache
from neuralsat.abstraction.bounding.problems.constrained import ConstrainedBound
from neuralsat.abstraction.constraints.domains.box import BoxDomain
from neuralsat.common.budget import Budget
from neuralsat.solver.tasks.optimization import OptimizationTask
from neuralsat.search.policies.fsb import FSB
from neuralsat.search.bab import run


class ActivationTests(unittest.TestCase):
    # Check that hidden partitions constrain bounds and reuse parent slope and beta state.
    def setUp(self):
        # Create a ReLU objective whose active and inactive children have known exact maxima.
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required.')
        self.settings = replace(DEFAULTS, slope_iterations=3, intermediate_iterations=0,
                                branch_iterations=2, search_splits=1, branch_candidates=2)
        graph = from_sequential(torch.nn.Sequential(torch.nn.ReLU()).cuda())
        value = torch.tensor([[-1., -2.]], device='cuda', dtype=torch.float64)
        inputs = {'input': Bounds(value, -value)}
        self.problem = ConstrainedBound(graph, inputs, graph.nodes[-1].name, (), 0., BoxDomain())
        self.cache, self.budget = BoundCache(), Budget(None)
        FSB().prepare(inputs, self.cache, self.settings)
        self.root = self.problem.bound(settings=self.settings, budget=self.budget, cache=self.cache)
        self.task = OptimizationTask(self.problem, inputs, self.root.upper, self.cache, self.settings, self.budget, None)

    def test_activation_children_preserve_cover_and_multipliers(self):
        # Verify split signs, inherited parameters, and bounds against exact ReLU child maxima.
        branch = FSB().split(self.task.root, self.task)
        self.assertFalse(branch.evaluated)
        self.task.evaluate(branch.children)
        self.assertEqual(len(branch.children), 2)
        cache = branch.children.cache.tensors
        torch.testing.assert_close(cache['split', 'sign'][:, 0], torch.tensor([-1., 1.], device='cuda', dtype=torch.float64))
        self.assertIn(('beta', ('output', self.problem.output), '__activation_splits'), cache)
        node = self.problem.graph.inputs[0]
        coordinate = int(cache['split', 'coordinate'][0, 0])
        self.assertEqual(float(cache['upper', node][1, coordinate]), 0.)
        self.assertEqual(float(cache['lower', node][0, coordinate]), 0.)
        self.assertEqual(float(branch.children.tensors['bound',][1, coordinate]), 0.)
        torch.testing.assert_close(branch.children.tensors['bound',].amax(0), self.root.upper[0])
        result = run(self.task, FSB(), self.settings, self.budget)
        self.assertEqual(result.splits, 1)
        torch.testing.assert_close(result.upperbound, self.root.upper)

    def test_small_batches_expand_complete_partitions_within_limits(self):
        # Enumerate all sign pairs and honor split and depth limits before bounding the children.
        settings = replace(self.settings, branch_min_batch_ratio=.1, search_batch_size=32,
                           search_splits=None)
        self.task.settings = settings
        result = FSB().split(self.task.root, self.task)
        self.assertEqual(result.count, 3)
        self.assertEqual(result.children.tensors['depth',].tolist(), [2]*4)
        history = result.children.cache.tensors
        signs = {tuple(row) for row in history['split', 'sign'][:, :2].tolist()}
        self.assertEqual(signs, {(-1., -1.), (-1., 1.), (1., -1.), (1., 1.)})
        coordinates = history['split', 'coordinate'][:, :2]
        self.assertTrue(bool((coordinates[:, 0] != coordinates[:, 1]).all()))
        self.task.evaluate(result.children)
        torch.testing.assert_close(result.children.tensors['bound',].amax(0), self.root.upper[0])
        self.assertEqual(FSB(0).split(self.task.root, self.task).count, 1)
        for limited in (replace(settings, search_depth=1), replace(settings, search_splits=2)):
            self.task.settings = limited
            result = FSB().split(self.task.root, self.task)
            self.assertEqual(result.count, 1)
            self.assertEqual(result.children.tensors['depth',].tolist(), [1, 1])

    def test_split_beta_improves_a_different_output_path(self):
        # Enforce x+1 >= 0 through beta even when the objective -x bypasses the split activation.
        from neuralsat.abstraction.representation.graph.structure import Graph, Node
        from neuralsat.abstraction.operators.linear.linear import Linear
        from neuralsat.abstraction.operators.activation.relu import ReLU
        from neuralsat.search.policies.activation import children
        weight = torch.ones((1, 1), device='cuda', dtype=torch.float64)
        graph = Graph(('x',), (Node('h', Linear(weight, weight[0]), ('x',)),
                              Node('relu', ReLU(), ('h',)), Node('y', Linear(-weight), ('x',))))
        inputs = {'x': Bounds(-2*weight, 2*weight)}
        settings = replace(self.settings, slope_iterations=100, branch_iterations=100, branch_learning_rate=0.1)
        cache = BoundCache()
        FSB().prepare(inputs, cache, settings)
        problem = ConstrainedBound(graph, inputs, 'y', (), -torch.inf, BoxDomain())
        root = problem.bound(settings=settings, cache=cache)
        task = OptimizationTask(problem, inputs, root.upper, cache, settings, Budget(None), None)
        ids = torch.zeros(1, device='cuda', dtype=torch.long)
        split = children(task.root, ids, ids, weight[0]*0, ('h',))
        task.evaluate(split)
        self.assertGreaterEqual(float(split.tensors['bound',][0, 0]), 1.-DEFAULTS.test_tolerance)
        self.assertLess(float(split.tensors['bound',][0, 0]), 1.05)
        beta = split.cache.state(('output', 'y')).beta['__activation_splits']
        self.assertGreater(float(beta[0, 0, 0]), 0.9)

    def test_activation_children_use_side_major_parent_order(self):
        # Preserve distinct parent state in positive-half then negative-half reference order.
        from neuralsat.search.policies.activation import children
        parents = self.task.root.select(torch.zeros(3, device='cuda', dtype=torch.long))
        parents.tensors['parent_id',] = torch.arange(3, device='cuda')
        coordinates = torch.tensor([0, 1, 0], device='cuda')
        points = torch.tensor([0., .25, -.25], device='cuda', dtype=torch.float64)
        result = children(parents, coordinates*0, coordinates, points, self.problem.graph.inputs)
        self.assertEqual(result.tensors['parent_id',].tolist(), [0, 1, 2, 0, 1, 2])
        self.assertEqual(result.cache.tensors['split', 'sign'][:, 0].tolist(), [-1., -1., -1., 1., 1., 1.])
        name = self.problem.graph.inputs[0]
        rows = torch.arange(3, device='cuda')
        torch.testing.assert_close(result.cache.tensors['lower', name][rows, coordinates], points)
        torch.testing.assert_close(result.cache.tensors['upper', name][rows+3, coordinates], points)

    def test_candidate_batching_preserves_decisions_and_parent_state(self):
        # Match single-pair and batched FSB decisions while preserving every parent tensor and search aggregate.
        indices = torch.zeros(3, device='cuda', dtype=torch.long)
        parents = self.task.root.select(indices)
        name = self.problem.graph.inputs[0]
        lower = torch.tensor([[-.8, -.2], [-.2, -1.8], [.1, -1.]], device='cuda', dtype=torch.float64)
        upper = torch.tensor([[.8, .2], [.2, 1.8], [.2, 1.]], device='cuda', dtype=torch.float64)
        parents.tensors['input_lower', name] = lower.clone()
        parents.tensors['input_upper', name] = upper.clone()
        parents.tensors['cache', 'lower', name] = lower.clone()
        parents.tensors['cache', 'upper', name] = upper.clone()
        original = {key: value.clone() for key, value in parents.tensors.items()}
        root = {key: value.clone() for key, value in self.task.root.tensors.items()}
        closed = self.task.closed.clone()
        results, calls = [], []
        for size in (1, 128):
            self.task.settings = replace(self.settings, search_batch_size=size)
            with patch.object(self.task, 'probe', wraps=self.task.probe) as probe:
                result = FSB().split(parents, self.task)
                self.assertGreater(probe.call_count, 0)
                self.assertTrue(all(len(call.args[0]) <= 2*size*self.task.settings.branch_probe_batch_multiplier for call in probe.call_args_list))
                calls.append(probe.call_count)
            self.assertFalse(result.evaluated)
            self.assertTrue(result.branched.all())
            results.append(result.children)
            self.assertEqual(set(parents.tensors), set(original))
            for key, value in original.items():
                torch.testing.assert_close(parents.tensors[key], value, rtol=0, atol=0)
            for key, value in root.items():
                torch.testing.assert_close(self.task.root.tensors[key], value, rtol=0, atol=0)
            torch.testing.assert_close(self.task.closed, closed, rtol=0, atol=0)
        self.assertGreater(calls[0], calls[1])
        self.assertEqual(calls[1], 1)
        self.assertEqual(results[0].cache.tensors['split', 'coordinate'][:3, 0].tolist(), [0, 1, 1])
        for key, value in results[0].tensors.items():
            torch.testing.assert_close(value, results[1].tensors[key], rtol=0, atol=0)
