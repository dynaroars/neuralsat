from dataclasses import replace
from unittest.mock import patch
import unittest
import torch
from neuralsat.settings import DEFAULTS
from neuralsat.abstraction import Bounds, from_sequential
from neuralsat.abstraction.representation.state.cache import BoundCache
from neuralsat.abstraction.bounding.intervals.refinement import refine


class ChildIntervalTests(unittest.TestCase):
    # Check inherited and propagated child intervals without discarding input partitions or empty domains.
    def setUp(self):
        # Build a batched CUDA rectifier and record its complete root enclosure cache.
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required.')
        self.graph = from_sequential(torch.nn.Sequential(torch.nn.ReLU()).cuda())
        self.root = torch.ones(2, 3, device='cuda')
        self.cache = BoundCache()
        self.settings = replace(DEFAULTS, intermediate_iterations=0, child_interval_policy='fixed')
        refine(self.graph, {'input': Bounds(-self.root, self.root)}, self.settings, cache=self.cache)

    def test_fixed_children_keep_narrowed_input_without_forward(self):
        # Restore hidden bounds directly while respecting each child's smaller input interval.
        inputs = {'input': Bounds(self.root*0, self.root*.25)}
        with patch.object(self.graph.nodes[0].operator, 'interval', side_effect=AssertionError('Unexpected child forward pass')):
            values = refine(self.graph, inputs, self.settings, cache=self.cache)
        torch.testing.assert_close(values['input'].lower, inputs['input'].lower)
        torch.testing.assert_close(values['input'].upper, inputs['input'].upper)
        torch.testing.assert_close(values[self.graph.nodes[0].name].upper, self.root)

    def test_explicit_refinement_recomputes_child_intervals(self):
        # Enable child tightening explicitly instead of changing the inherited optimization problem implicitly.
        inputs = {'input': Bounds(self.root*0, self.root*.25)}
        operator = self.graph.nodes[0].operator
        with patch.object(operator, 'interval', wraps=operator.interval) as calls:
            values = refine(self.graph, inputs, replace(self.settings, refine_children=True), cache=self.cache)
        self.assertGreater(calls.call_count, 0)
        torch.testing.assert_close(values[self.graph.nodes[0].name].upper, self.root*.25)

    def test_optional_children_retain_propagated_improvements(self):
        # Tighten cached child intervals when enabled without requesting another intermediate CROWN optimization.
        inputs = {'input': Bounds(self.root*0, self.root*.25)}
        with patch('neuralsat.abstraction.bounding.intervals.refinement.optimize', side_effect=AssertionError('Unexpected child CROWN refinement')):
            values = refine(self.graph, inputs, replace(DEFAULTS, child_interval_policy='propagated'), cache=self.cache)
        torch.testing.assert_close(values[self.graph.nodes[0].name].upper, self.root*.25)
        torch.testing.assert_close(self.cache.tensors['upper', self.graph.nodes[0].name], self.root*.25)

    def test_contradictory_cached_splits_remain_infeasible(self):
        # Mark reversed split endpoints and preserve existing empty-row flags through valid placeholder restoration.
        name = self.graph.nodes[0].name
        self.cache.tensors['lower', name] = self.cache.tensors['lower', name].clone()
        self.cache.tensors['lower', name][0, 1] = 2.
        self.cache.tensors['infeasible',] = torch.tensor([False, True], device='cuda')
        values = refine(self.graph, {'input': Bounds(-self.root, self.root)}, self.settings, cache=self.cache)
        self.assertEqual(self.cache.tensors['infeasible',].tolist(), [True, True])
        self.assertTrue(bool((values[name].lower <= values[name].upper).all()))
        torch.testing.assert_close(values[name].lower[1], torch.zeros_like(self.root[1]))
