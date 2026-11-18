from dataclasses import replace
import unittest
import torch
from neuralsat.settings import DEFAULTS
from neuralsat.abstraction.bounding.intervals.bounds import Bounds
from neuralsat.abstraction.representation.graph.structure import Graph, Node
from neuralsat.abstraction.representation.graph.sequential import from_sequential
from neuralsat.abstraction.bounding.intervals.propagation import propagate
from neuralsat.abstraction.operators.batch import BatchLift
from neuralsat.abstraction.bounding.providers.slopes.spatial import Spatial
from neuralsat.abstraction.bounding.providers.objective import IntermediateObjective
from neuralsat.abstraction.bounding.providers.joint import JointBounds


class SpatialSlopeTests(unittest.TestCase):
    # Compare shared spatial parameters across chunk boundaries and mixed coefficient representations.
    def setUp(self):
        # Require CUDA and keep all sharing thresholds explicit in small regression fixtures.
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required; CPU fallback prohibited.')
        torch.manual_seed(DEFAULTS.test_seed)
        self.settings = replace(DEFAULTS, intermediate_slope_policy='spatial', spatial_slope_threshold=1,
                                joint_checkpoint=False, intermediate_chunk_size=32)

    def graph(self, kernel=3, samples=None):
        # Build two rectifiers with a configurable receptive field and optional model-sample axis.
        model = torch.nn.Sequential(torch.nn.Conv2d(1, 2, 1), torch.nn.ReLU(),
                                    torch.nn.Conv2d(2, 2, kernel, padding=kernel//2), torch.nn.ReLU(),
                                    torch.nn.Conv2d(2, 2, 1), torch.nn.ReLU()).cuda().double()
        with torch.no_grad():
            for layer in model:
                if isinstance(layer, torch.nn.Conv2d):
                    layer.bias.zero_()
        graph = from_sequential(model)
        shape = (2, 1, 8, 8)
        if samples is not None:
            graph = Graph(graph.inputs, tuple(Node(node.name, BatchLift(node.operator), node.parents) for node in graph.nodes))
            shape = (2, samples, 1, 8, 8)
        lower = -torch.ones(shape, device='cuda', dtype=torch.float64)
        inputs = {'input': Bounds(lower, -lower)}
        return graph, inputs, propagate(graph, inputs)

    def objectives(self, graph, bounds, positions, chunks):
        # Build one target-wide bank and every requested chunk that consumes its shared rows.
        allocation = Spatial(graph, '4', positions, bounds, self.settings, None, None)
        result = [IntermediateObjective(graph, '4', chunk, bounds, self.settings, None, allocation) for chunk in chunks]
        for parameter in allocation.parameters.values():
            parameter.requires_grad_()
        return allocation, result

    def test_shared_gradients_and_chunk_invariance(self):
        # Accumulate gradients from different spatial chunks into exactly the same channel and sign banks.
        graph, _, bounds = self.graph()
        positions = torch.tensor([0, 1, 2, 64, 65], device='cuda')
        for checkpoint in (False, True):
            self.settings = replace(self.settings, joint_checkpoint=checkpoint)
            bank, chunks = self.objectives(graph, bounds, positions, (positions[:2], positions[2:]))
            reference, full = self.objectives(graph, bounds, positions, (positions,))
            for name in bank.parameters:
                self.assertIs(chunks[0].state.slope[name], chunks[1].state.slope[name])
                self.assertEqual(bank.parameters[name].shape[:2], (2, 4))
            pieces = [chunk.evaluate(bounds) for chunk in chunks]
            actual = torch.cat([value[:, :chunk.positions.numel()] for value, chunk in zip(pieces, chunks)]
                               +[value[:, chunk.positions.numel():] for value, chunk in zip(pieces, chunks)], 1)
            expected = full[0].evaluate(bounds)
            torch.testing.assert_close(actual, expected)
            weights = torch.arange(1, actual.shape[1]+1, device='cuda', dtype=actual.dtype)
            gradients = torch.autograd.grad((actual*weights).sum(), tuple(bank.parameters.values()))
            references = torch.autograd.grad((expected*weights).sum(), tuple(reference.parameters.values()))
            self.assertTrue(any(torch.count_nonzero(value) for value in gradients))
            for actual_gradient, reference_gradient in zip(gradients, references):
                torch.testing.assert_close(actual_gradient, reference_gradient)
            self.assertTrue(torch.all(chunks[0].layout.indices['3'][:2] < 2))
            self.assertTrue(torch.all(chunks[0].layout.indices['3'][2:] >= 2))

    def test_dense_conversion_keeps_independent_rows(self):
        # Share later local rectifiers while retaining independent rows after an oversized receptive field.
        graph, _, bounds = self.graph(kernel=9)
        positions = torch.tensor([0, 1, 64, 65], device='cuda')
        bank, chunks = self.objectives(graph, bounds, positions, (positions[:2], positions[2:]))
        self.assertIn('3', bank.parameters)
        self.assertNotIn('1', bank.parameters)
        self.assertIs(chunks[0].state.slope['3'], chunks[1].state.slope['3'])
        self.assertIsNot(chunks[0].state.slope['1'], chunks[1].state.slope['1'])
        self.assertNotIn('1', chunks[0].layout.indices)

    def test_model_axes_and_threshold(self):
        # Keep model samples and bound directions separate and preserve the strict sharing threshold.
        graph, _, bounds = self.graph(samples=2)
        positions = torch.tensor([0, 1, 128, 129], device='cuda')
        bank, chunks = self.objectives(graph, bounds, positions, (positions,))
        self.assertEqual(bank.parameters['3'].shape[:3], (2, 4, 2))
        torch.testing.assert_close(chunks[0].layout.indices['3'], torch.tensor([0, 0, 1, 1, 2, 2, 3, 3], device='cuda'))
        configured = replace(self.settings, spatial_slope_threshold=positions.numel())
        allocation = Spatial(graph, '4', positions, bounds, configured, None, None)
        objective = IntermediateObjective(graph, '4', positions, bounds, configured, None, allocation)
        self.assertFalse(objective.layout.indices)
        self.assertEqual(objective.state.slope['3'].shape[1], 2*positions.numel())

    def test_provider_deduplicates_shared_parameters(self):
        # Supply Adam with one leaf tensor per shared bank instead of repeating it for each chunk.
        graph, inputs, bounds = self.graph()
        provider = JointBounds(graph, bounds, inputs, self.settings, None, None)
        self.assertEqual(len(provider.parameters), len({id(value) for value in provider.parameters}))
        referenced = [value for chunks in provider.objectives.values() for chunk in chunks for value in chunk.parameters]
        self.assertLess(len(provider.parameters), len(referenced))
