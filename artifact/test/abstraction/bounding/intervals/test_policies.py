import unittest
from unittest.mock import patch
import torch
from neuralsat.abstraction import from_sequential
from neuralsat.abstraction.bounding.intervals.bounds import Bounds
from neuralsat.abstraction.representation.state.cache import BoundCache
from neuralsat.abstraction.bounding.intervals.propagation import propagate
from neuralsat.abstraction.bounding.intervals.policies import policies


class ProbeIntervalTests(unittest.TestCase):
    # Check that heuristic interval policies share valid domains while controlling recomputation.
    def test_propagated_probes_keep_stronger_certificates(self):
        # Select propagated probes and retain the stronger affine or interval certificate independently per row.
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required.')
        crown = torch.tensor([-2., 3.], device='cuda')
        interval = torch.tensor([-1., 2.], device='cuda')
        result = policies.resolve('propagated').combine(crown, interval)
        torch.testing.assert_close(result, torch.tensor([-1., 3.], device='cuda'))

    def test_fixed_enclosures_preserve_input_partition_without_forward_pass(self):
        # Retain inherited nonlinear intervals while applying a narrowed input partition exactly.
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required.')
        graph = from_sequential(torch.nn.Sequential(torch.nn.ReLU()).cuda())
        root = torch.ones((2, 3), device='cuda')
        cache = BoundCache()
        cache.retain_intervals(propagate(graph, {'input': Bounds(-root, root)}))
        inputs = {'input': Bounds(root*0, root*.25)}
        before = {key: value.clone() for key, value in cache.tensors.items()}
        with patch.object(graph.nodes[0].operator, 'interval', side_effect=AssertionError('Unexpected forward pass')):
            fixed = policies.resolve('fixed').intervals(graph, inputs, cache)
        refined = policies.resolve('propagated').intervals(graph, inputs, BoundCache(dict(before)))
        torch.testing.assert_close(fixed['input'].upper, inputs['input'].upper)
        torch.testing.assert_close(fixed[graph.nodes[0].name].upper, root)
        torch.testing.assert_close(refined[graph.nodes[0].name].upper, root*.25)
        for key, value in before.items():
            torch.testing.assert_close(cache.tensors[key], value, rtol=0, atol=0)
