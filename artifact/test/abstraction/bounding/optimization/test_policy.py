from dataclasses import replace
from unittest.mock import patch
import unittest
import torch
from neuralsat.settings import DEFAULTS
from neuralsat.abstraction.bounding.intervals.bounds import Bounds
from neuralsat.abstraction.representation.graph.structure import Graph, Node
from neuralsat.abstraction.bounding.intervals.propagation import propagate
from neuralsat.abstraction.operators import Conv2d, ReLU
from neuralsat.abstraction.bounding.providers.objective import IntermediateObjective
from neuralsat.abstraction.bounding.optimization.policy import current, scope
from neuralsat.abstraction.representation.wedges.convolution import prefer_dense


class PolicyRecorder:
    # Record the actual sparse convolution policy during forward and checkpoint recomputation.
    def __init__(self):
        # Keep observed execution settings for each coefficient representation decision.
        self.observed = []

    def __call__(self, wedge, operator, bounds, settings=None):
        # Preserve actual representation selection while recording the effective task-local policy.
        self.observed.append(current())
        return prefer_dense(wedge, operator, bounds, settings)


class CheckpointPolicyTests(unittest.TestCase):
    # Ensure checkpoint recomputation restores the objective's policy independently of its caller.
    def test_checkpoint_uses_stored_policy_and_restores_caller(self):
        # Recompute differentiable convolution bounds under a different surrounding execution policy.
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required.')
        module = torch.nn.Conv2d(1, 1, 1, bias=False).cuda().double()
        with torch.no_grad():
            module.weight.fill_(1)
        graph = Graph(('x',), (Node('h', Conv2d(module), ('x',)), Node('r', ReLU(), ('h',)),
                              Node('y', Conv2d(module), ('r',))))
        lower = torch.full((1, 1, 4, 4), -1., device='cuda', dtype=torch.float64)
        values = propagate(graph, {'x': Bounds(lower, lower+3)})
        configured = replace(DEFAULTS, sparse_convolution_max_bytes=1, joint_checkpoint=True, spatial_intermediate_representation='sparse')
        objective = IntermediateObjective(graph, 'y', torch.tensor([5], device='cuda'), values, configured, None)
        for parameter in objective.parameters:
            parameter.requires_grad_()
        recorder = PolicyRecorder()
        caller = replace(DEFAULTS, sparse_convolution_max_bytes=2)
        with patch('neuralsat.abstraction.representation.wedges.convolution.prefer_dense', recorder):
            result = objective.evaluate(values)
            forward_calls = len(recorder.observed)
            with scope(caller):
                result.sum().backward()
                self.assertIs(current(), caller)
        self.assertGreater(len(recorder.observed), forward_calls)
        self.assertTrue(all(value is configured for value in recorder.observed))
        self.assertTrue(any(parameter.grad is not None and parameter.grad.abs().sum() > 0
                            for parameter in objective.parameters))
        self.assertIs(current(), DEFAULTS)
