from dataclasses import replace
from types import SimpleNamespace
import unittest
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
from neuralsat.search.policies.width import Width
from neuralsat.search.policies.alternatives import alternatives
from neuralsat.search.scoring.partitions import distinct


class AlternativeTests(unittest.TestCase):
    # Check complete shallow partitions, parent identities, and warm-state preservation on CUDA.
    def setUp(self):
        # Build several independently splittable coordinates with an actual CROWN cache.
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required.')
        settings = replace(DEFAULTS, slope_iterations=2, intermediate_iterations=0, branch_iterations=2)
        graph = from_sequential(torch.nn.Sequential(torch.nn.ReLU()).cuda())
        value = torch.tensor([[-1., -2., -3.]], device='cuda')
        inputs, cache = {'input': Bounds(value, -value)}, BoundCache()
        problem = ConstrainedBound(graph, inputs, graph.nodes[-1].name, (), 0., BoxDomain())
        FSB().prepare(inputs, cache, settings)
        root = problem.bound(settings=settings, cache=cache)
        self.task = OptimizationTask(problem, inputs, root.upper, cache, settings, Budget(None), None)
        self.task.remaining_splits = None

    def test_alternatives_are_distinct_single_splits(self):
        # Produce three alternative binary partitions per parent rather than a depth-three tree.
        batch = self.task.root.select(torch.zeros(2, device='cuda', dtype=torch.long))
        batch.tensors['parent_id',] = torch.tensor([11, 23], device='cuda')
        result = alternatives(FSB(), batch, self.task, 8)
        self.assertEqual(len(result.children), 12)
        self.assertEqual(result.children.tensors['depth',].tolist(), [1]*12)
        torch.testing.assert_close(result.children.tensors['parent_id',], batch.tensors['parent_id',][result.parent_index])
        history = result.children.cache.tensors
        for pair in result.pair_id.unique():
            rows = (result.pair_id == pair).nonzero().flatten()
            self.assertEqual(rows.numel(), 2)
            self.assertEqual(result.parent_index[rows].unique().numel(), 1)
            self.assertEqual(history['split', 'coordinate'][rows, 0].unique().numel(), 1)
            self.assertEqual(sorted(history['split', 'sign'][rows, 0].tolist()), [-1., 1.])
        for parent in range(2):
            rows = result.parent_index == parent
            self.assertEqual(history['split', 'coordinate'][rows, 0].unique().numel(), 3)
        for key, value in batch.tensors.items():
            if key[:2] == ('cache', 'slope'):
                torch.testing.assert_close(result.children.tensors[key], value[result.parent_index])

    def test_split_allowance_preserves_complete_pairs(self):
        # Truncate the number of partitions without ever dropping one side of a split.
        self.task.remaining_splits = 2
        result = alternatives(FSB(), self.task.root, self.task, 3)
        self.assertEqual(len(result.children), 4)
        self.assertEqual(result.pair_id.bincount().tolist(), [2, 2])
        self.task.remaining_splits = 0
        for policy in (FSB(), Width()):
            self.assertEqual(len(alternatives(policy, self.task.root, self.task, 3).children), 0)

    def test_width_mapping_retains_interleaved_parent_order(self):
        # Map input partitions without assuming the activation policy's side-major ordering.
        batch = self.task.root.select(torch.zeros(3, device='cuda', dtype=torch.long))
        self.task.remaining_splits = 2
        result = alternatives(Width(), batch, self.task, 7)
        self.assertEqual(result.parent_index.tolist(), [0, 0, 1, 1])
        self.assertEqual(result.pair_id.tolist(), [0, 0, 1, 1])
        left, right = result.children.inputs['input'].lower, result.children.inputs['input'].upper
        self.assertTrue(bool((left <= right).all()))

    def test_zero_requested_alternatives_returns_no_partitions(self):
        # Preserve the entire parent frontier when exploration requests no additional splits.
        for policy in (FSB(), Width()):
            self.assertEqual(len(alternatives(policy, self.task.root, self.task, 0).children), 0)

    def test_fanout_merges_same_point_but_retains_distinct_partitions(self):
        # Deduplicate shared activation inputs without conflating different split points or parents.
        table = SimpleNamespace(layers=torch.tensor([0, 0, 0, 1], device='cuda'),
                                coordinates=torch.tensor([0, 0, 0, 0], device='cuda'),
                                points=torch.tensor([[0., 0., .5, 0.], [0., .5, .5, 0.]], device='cuda'))
        priority = torch.tensor([[1., 9., 4., 2.], [8., 3., 6., 7.]], device='cuda')
        output = distinct(table, torch.arange(2, device='cuda'), priority)
        expected = torch.tensor([[9., -torch.inf, 4., 2.], [8., 6., -torch.inf, 7.]], device='cuda')
        torch.testing.assert_close(output, expected)
        priority[0, 0] = -torch.inf
        packed = distinct(table, torch.arange(2, device='cuda'), priority, separate_points=False)
        expected = torch.tensor([[-torch.inf, 9., -torch.inf, 2.], [8., -torch.inf, -torch.inf, 7.]], device='cuda')
        torch.testing.assert_close(packed, expected)

    def test_unknown_policy_requires_explicit_partition_mapping(self):
        # Reject policies whose child order cannot establish a complete alternative cover.
        with self.assertRaises(NotImplementedError):
            alternatives(SimpleNamespace(), self.task.root, self.task, 2)
