from dataclasses import replace
import unittest
import torch
from neuralsat.settings import DEFAULTS
from neuralsat.abstraction import from_sequential
from neuralsat.abstraction.bounding.intervals.bounds import Bounds
from neuralsat.abstraction.representation.state.relaxation import BoundState
from neuralsat.abstraction.bounding.intervals.propagation import propagate
from neuralsat.abstraction.bounding.optimization.optimizer import optimize


class WarmStateTests(unittest.TestCase):
    # Check that inherited parameters cannot weaken freshly available child relaxations.
    def test_child_retains_fresh_bound_without_gradient_iterations(self):
        # Reject an inherited unit slope when a fresh zero slope gives the tighter child lower bound.
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required.')
        graph = from_sequential(torch.nn.Sequential(torch.nn.ReLU()).cuda())
        lower = torch.tensor([[-2.]], device='cuda', dtype=torch.float64)
        values = propagate(graph, {'input': Bounds(lower, -lower/2)})
        node = graph.nodes[-1].name
        objective = lower.new_ones(1, 1, 1)
        warm = BoundState({node: objective.float()})
        result = optimize(graph, values, {node: objective}, warm_state=warm,
                          settings=replace(DEFAULTS, branch_iterations=0))
        torch.testing.assert_close(result.result.lower, lower.new_zeros(1, 1))
        torch.testing.assert_close(result.state.slope[node], torch.zeros_like(warm.slope[node]))
