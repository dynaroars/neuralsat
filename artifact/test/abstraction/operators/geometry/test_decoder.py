from dataclasses import replace
import unittest
import torch

import neuralsat as ns
from neuralsat.abstraction import Bounds, BoundState, backward, propagate
from neuralsat.abstraction.representation.graph.structure import Graph, Node
from neuralsat.abstraction.bounding.optimization.optimizer import optimize
from neuralsat.abstraction.bounding.intervals.refinement import refine
from neuralsat.abstraction.constraints.affine.base import Constraint
from neuralsat.abstraction.operators.geometry import DecoderBranches, BranchMargin
from neuralsat.compiler import lower
from neuralsat.settings import DEFAULTS
from artifact.support.decoder import branches, margin


class DecoderTests(unittest.TestCase):
    # Group regression checks for decoder behavior.
    def setUp(self):
        # Create the fixtures and execution settings used by this group of regression tests.
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is required.')
        torch.manual_seed(DEFAULTS.test_seed)
        self.options = {'device': 'cuda', 'dtype': torch.float64}
        self.anchors = torch.tensor([[1., 1., 2., 2.], [1.2, .7, 1.5, 1.]], **self.options)
        self.reference = torch.tensor([0., 0., 2., 2.], **self.options)
        self.threshold = torch.tensor(.5, **self.options)
        self.settings = replace(DEFAULTS, slope_iterations=2, intermediate_iterations=1, slope_dtype='float64',
                                fused_feature_chunk=2, fused_objective_chunk=2)

    def test_batched_branch_planes_enclose_true_decoder(self):
        # Check batched branch planes enclose true decoder.
        operator = DecoderBranches(self.anchors, self.reference, self.threshold, (2,), self.settings)
        center = torch.randn(2, 2, 4, **self.options)*.05
        inputs = Bounds(center-.12, center+.09)
        intervals = operator.interval(inputs)
        wedge = torch.randn(2, 3, 2, 17, **self.options)
        slope = operator.initialize_slope((inputs,), 3).requires_grad_()
        parents, bias = operator.backward(wedge, (inputs,), slope)
        self.assertTrue(torch.isfinite(parents[0]).all())
        for _ in range(10):
            coordinates = inputs.lower+(inputs.upper-inputs.lower)*torch.rand_like(center)
            offsets = coordinates@operator.basis
            values = branches(offsets, self.anchors, self.reference, self.threshold)
            torch.testing.assert_close(operator.forward(coordinates), values, rtol=0, atol=DEFAULTS.test_tolerance)
            torch.testing.assert_close(BranchMargin().forward(values), margin(offsets, self.anchors, self.reference, self.threshold),
                                       rtol=0, atol=DEFAULTS.test_tolerance)
            self.assertTrue((values >= intervals.lower-DEFAULTS.test_tolerance).all())
            self.assertTrue((values <= intervals.upper+DEFAULTS.test_tolerance).all())
            actual = (wedge*values[:, None]).flatten(2).sum(-1)
            plane = (parents[0]*coordinates[:, None]).flatten(2).sum(-1)+bias
            self.assertTrue((actual >= plane-DEFAULTS.test_tolerance).all())
        (parents[0].sum()+bias.sum()).backward()
        self.assertTrue(torch.isfinite(slope.grad).all())

    def test_fused_node_survives_language_lowering(self):
        # Check fused node survives language lowering.
        offsets = ns.Tensor('offsets', shape=(1, 2, 4))
        expression = ns.DecoderIoUMargin(offsets, anchors=self.anchors, reference_box=self.reference, threshold=.5)
        self.assertEqual(expression.operator, 'decoder_iou_margin')
        value = torch.randn(2, 1, 2, 4, **self.options)*.05
        compiled = lower(ns.Specification(ns.Any(expression < 0)), {'offsets': Bounds(value, value)}, settings=self.settings)
        operators = [node.operator for node in compiled.graph.nodes]
        self.assertEqual(sum(isinstance(item, DecoderBranches) for item in operators), 1)
        self.assertEqual(sum(isinstance(item, BranchMargin) for item in operators), 1)
        values = propagate(compiled.graph, compiled.inputs)
        result = values[compiled.expressions[id(expression)]]
        actual = margin(value, self.anchors, self.reference, self.threshold)
        torch.testing.assert_close(result.lower, actual, atol=DEFAULTS.test_tolerance, rtol=0)
        torch.testing.assert_close(result.upper, actual, atol=DEFAULTS.test_tolerance, rtol=0)

    def test_shared_optimizer_and_refinement_accept_fused_parameters(self):
        # Check shared optimizer and refinement accept fused parameters.
        operator = DecoderBranches(self.anchors[:1], self.reference, self.threshold, (1,), self.settings)
        graph = Graph(('coordinates',), (Node('branches', operator, ('coordinates',)), Node('margin', BranchMargin(), ('branches',))))
        center = torch.zeros(2, 1, 4, **self.options)
        inputs = {'coordinates': Bounds(center-.05, center+.05)}
        values = propagate(graph, inputs)
        objective = torch.ones(2, 1, 1, 17, **self.options)
        initial = backward(graph, values, {'branches': objective}, BoundState()).lower
        optimized = optimize(graph, values, {'branches': objective}, settings=self.settings)
        self.assertTrue((optimized.result.lower >= initial-DEFAULTS.test_tolerance).all())
        refined = refine(graph, inputs, replace(self.settings, intermediate_chunk_size=2))
        self.assertTrue((refined['margin'].lower >= values['margin'].lower-DEFAULTS.test_tolerance).all())

    def test_constraints_warm_start_and_cache_changes(self):
        # Check constraints warm start and cache changes.
        operator = DecoderBranches(self.anchors[:1], self.reference, self.threshold, (1,), self.settings)
        graph = Graph(('coordinates',), (Node('branches', operator, ('coordinates',)),))
        center = torch.zeros(2, 1, 4, **self.options)
        inputs = {'coordinates': Bounds(center-.1, center+.1)}
        values = propagate(graph, inputs)
        coefficients = torch.zeros(2, 1, 1, 4, **self.options)
        coefficients[..., 0] = 1
        constraint = Constraint('score_region', {'coordinates': coefficients}, torch.zeros(2, 1, **self.options))
        objective = torch.randn(2, 2, 1, 17, **self.options)
        optimized = optimize(graph, values, {'branches': objective}, (constraint,), settings=self.settings)
        warm = optimize(graph, values, {'branches': objective}, (constraint,), warm_state=optimized.state,
                        settings=replace(self.settings, branch_iterations=1))
        self.assertTrue((warm.result.lower >= optimized.result.lower-DEFAULTS.test_tolerance).all())
        for _ in range(5):
            coordinates = center+(torch.rand_like(center)*2-1)*.1
            coordinates[..., 0] = -coordinates[..., 0].abs()
            actual = (objective*operator.forward(coordinates)[:, None]).flatten(2).sum(-1)
            self.assertTrue((actual >= warm.result.lower-DEFAULTS.test_tolerance).all())
        first = operator.interval(inputs['coordinates'])
        inputs['coordinates'].lower.add_(.01)
        changed = operator.interval(inputs['coordinates'])
        fresh = DecoderBranches(self.anchors[:1], self.reference, self.threshold, (1,), self.settings).interval(inputs['coordinates'])
        torch.testing.assert_close(changed.lower, fresh.lower, rtol=0, atol=0)
        self.assertFalse(torch.equal(first.lower, changed.lower))

    def test_inference_tensors_do_not_reuse_stale_relaxations(self):
        # Check inference tensors do not reuse stale relaxations.
        operator = DecoderBranches(self.anchors[:1], self.reference, self.threshold, (1,), self.settings)
        with torch.inference_mode():
            low = torch.full((1, 1, 4), -.1, **self.options)
            high = torch.full_like(low, .1)
            value = Bounds(low, high)
            first = operator.interval(value)
            low.add_(.02)
            second = operator.interval(value)
            self.assertFalse(torch.equal(first.lower, second.lower))

    def test_invalid_geometry_and_decoder_contract(self):
        # Check invalid geometry and decoder contract.
        offsets = ns.Tensor('offsets', shape=(2, 4))
        with self.assertRaises(ValueError):
            ns.DecoderIoUMargin(offsets, anchors=[[0, 0, -1, 1]], reference_box=[0, 0, 1, 1], threshold=.5)
        with self.assertRaises(ValueError):
            ns.DecoderIoUMargin(offsets, anchors=[[0, 0, 1, 1]], reference_box=[0, 0, 0, 1], threshold=.5)
        with self.assertRaises(ValueError):
            ns.DecoderIoUMargin(offsets, anchors=[[0, 0, 1, 1]], reference_box=[0, 0, 1, 1], threshold=1.5)


if __name__ == '__main__':
    unittest.main()
