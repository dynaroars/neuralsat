from dataclasses import replace
import unittest
import torch
from neuralsat.settings import DEFAULTS
from neuralsat.abstraction.bounding.intervals.bounds import Bounds
from neuralsat.abstraction.representation.state.cache import BoundCache
from neuralsat.abstraction.representation.state.relaxation import restore_parameters
from neuralsat.search.domains.batch import DomainBatch
from neuralsat.search.domains.storage import DomainStorage
from neuralsat.search.policies.width import Width
from neuralsat.abstraction.operators.activation.relu import ReLU
from neuralsat.solver.tasks.verification import VerificationTask


class DynamicTests(unittest.TestCase):
    # Exercise growing branch histories and reference score semantics independently of model size.
    def setUp(self):
        # Allocate all neural bound data on CUDA with deliberately small initial history capacity.
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required.')
        self.settings = replace(DEFAULTS, split_history_capacity=2, domain_initial_capacity=2)
        self.value = torch.tensor([[1.]], device='cuda', dtype=torch.float64)

    def test_mixed_history_and_beta_growth(self):
        # Preserve old decision slots while deeper siblings grow history and beta columns independently.
        cache = BoundCache({('beta', 'goal', 'splits'): self.value[:, None].clone()})
        root = DomainBatch.root({'x': Bounds(-self.value, self.value)}, self.value[:, 0], cache, self.settings)
        storage = DomainStorage(root, self.settings)
        child = root
        for depth in range(6):
            child = Width().split(child).children.select(torch.tensor([0], device='cuda'))
        child.tensors['cache', 'beta', 'goal', 'splits'] = torch.arange(6, device='cuda', dtype=torch.float64)[None, None]
        storage.append(child)
        restored = storage.select(torch.arange(2))
        self.assertEqual(restored.tensors['depth',].tolist(), [0, 6])
        self.assertTrue((restored.tensors['history_coordinate',][0] == -1).all())
        self.assertEqual(restored.tensors['cache', 'beta', 'goal', 'splits'][0, 0].tolist(), [1., 0., 0., 0., 0., 0.])
        self.assertEqual(restored.tensors['cache', 'beta', 'goal', 'splits'][1, 0].tolist(), list(map(float, range(6))))
        combined = DomainBatch.concatenate([root, child])
        self.assertEqual(len(combined), 2)
        self.assertEqual(combined.tensors['history_coordinate',].shape[1], 6)

    def test_missing_slope_uses_initializer_and_beta_keeps_prefix(self):
        # Restore absent slope from its initializer and preserve beta slots while extending with zeros.
        target = {'relu': self.value.expand(2, 3).clone()}
        source = {'relu': torch.zeros_like(target['relu'])}
        present = {'relu': torch.tensor([True, False], device='cuda')}
        restore_parameters(target, source, present=present)
        torch.testing.assert_close(target['relu'][0], torch.zeros(3, device='cuda', dtype=torch.float64))
        torch.testing.assert_close(target['relu'][1], torch.ones(3, device='cuda', dtype=torch.float64))
        beta = {'split': self.value.new_zeros(1, 2, 5)}
        restore_parameters(beta, {'split': self.value.new_full((1, 2, 2), .7)}, resize=True)
        torch.testing.assert_close(beta['split'][..., :2], self.value.new_full((1, 2, 2), .7))
        self.assertFalse(beta['split'][..., 2:].any())

    def test_reference_scores_and_max_child_reducer(self):
        # Match the reference bias formula and select the stronger child margin rather than the weaker one.
        lower = self.value.new_tensor([[-2., -1.]])
        upper = self.value.new_tensor([[1., 3.]])
        wedge = self.value.new_tensor([[[-3., 2.], [1., -4.]]])
        bias = self.value.new_tensor([[.5, -2.]])
        (primary, backup), _ = ReLU().branch_scores(Bounds(lower, upper), [wedge], bias)
        slope = upper/(upper-lower)
        intercept = -lower*slope
        reference = (torch.maximum(bias[:, None]*wedge*(slope[:, None]-1), bias[:, None]*wedge*slope[:, None])
                     + wedge.clamp(max=0)*intercept[:, None]).abs().mean(1)
        torch.testing.assert_close(primary, reference)
        torch.testing.assert_close(backup, -(wedge.clamp(max=0)*intercept[:, None]).mean(1))
        margins = self.value.new_tensor([[10., -10.], [1., 1.]])
        self.assertEqual(int(VerificationTask.combine_probe(None, margins).argmax()), 0)

    def test_bad_schema_preserves_pending_cover(self):
        # Reject missing fixed columns before changing the stored domain cover.
        root = DomainBatch.root({'x': Bounds(-self.value, self.value)}, self.value[:, 0], BoundCache(), self.settings)
        storage = DomainStorage(root, self.settings)
        malformed = root.select(torch.tensor([0], device='cuda'))
        del malformed.tensors['input_lower', 'x']
        with self.assertRaises(ValueError):
            storage.append(malformed)
        self.assertEqual(len(storage), 1)
        torch.testing.assert_close(storage.values(('input_lower', 'x')), -self.value.cpu())
        with self.assertRaises(ValueError):
            DomainBatch.concatenate([root, malformed])

    def test_inherited_split_propagates_and_empty_intersection_is_recorded(self):
        # Apply inherited hidden bounds before downstream propagation and retain impossible-child flags.
        from neuralsat.abstraction.representation.graph.structure import Graph, Node
        from neuralsat.abstraction.operators.linear.linear import Linear
        from neuralsat.abstraction.bounding.intervals.propagation import propagate
        graph = Graph(('x',), (Node('h', Linear(self.value), ('x',)), Node('r', ReLU(), ('h',)),
                              Node('out', Linear(2*self.value), ('r',))))
        inputs = {'x': Bounds(-self.value, self.value)}
        cache = BoundCache({('lower', 'h'): -self.value, ('upper', 'h'): self.value*0})
        values = propagate(graph, inputs, cache)
        torch.testing.assert_close(values['out'].upper, self.value*0)
        cache = BoundCache({('lower', 'h'): 2*self.value, ('upper', 'h'): 3*self.value})
        propagate(graph, inputs, cache)
        self.assertTrue(cache.tensors['infeasible',].all())
