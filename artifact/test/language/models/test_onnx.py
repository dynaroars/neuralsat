from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest
import onnx
from onnx import helper, TensorProto
import torch
import neuralsat as ns
from neuralsat.compiler import lower
from neuralsat.abstraction import Bounds, propagate


class OnnxSignatureTests(unittest.TestCase):
    # Infer symbolic network outputs from ONNX metadata without requiring caller-supplied shapes.
    def setUp(self):
        # Allocate isolated ONNX fixtures without changing the caller's device or random state.
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name)/'network.onnx'

    def save(self, nodes, inputs, outputs, initializers=()):
        # Write an ONNX graph with explicit opset and output ordering for each signature test.
        graph = helper.make_graph(nodes, 'signature', inputs, outputs, initializer=initializers)
        onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid('', 18)]), self.path)

    def port(self, name, shape, dtype=TensorProto.FLOAT):
        # Declare an ONNX tensor port while distinguishing scalar and unknown-rank shapes.
        return helper.make_tensor_value_info(name, dtype, shape)

    def test_dynamic_input_and_inferred_output(self):
        # Infer a flattened output from concrete input dimensions without loading a CUDA model.
        self.save([helper.make_node('Flatten', ['pixels'], ['scores'], axis=1)],
                  [self.port('pixels', ['batch', 2, 3])], [self.port('scores', None)])
        before = self.path.read_bytes()
        rng = torch.get_rng_state().clone()
        with patch('neuralsat.model.onnx.reader.load_onnx', side_effect=AssertionError('Unexpected model execution')):
            network = ns.Network.from_onnx(self.path, inputs={'image': (4, 2, 3)})
        self.assertEqual(network.outputs['scores'], ns.Port((4, 6), 'float32'))
        self.assertEqual(network(ns.Tensor('x', shape=(4, 2, 3))).shape, (4, 6))
        self.assertEqual(network.source, self.path)
        self.assertEqual(self.path.read_bytes(), before)
        torch.testing.assert_close(torch.get_rng_state(), rng, rtol=0, atol=0)

    def test_multiple_outputs_keep_model_order_and_types(self):
        # Preserve declared output order and Boolean, integer, and scalar tensor signatures.
        self.save([helper.make_node('Identity', ['x'], ['float_output'])], [self.port('x', [])],
                  [self.port('flag', [], TensorProto.BOOL), self.port('float_output', []),
                   self.port('indices', [0], TensorProto.INT64)],
                  [helper.make_tensor('flag', TensorProto.BOOL, [], [True]),
                   helper.make_tensor('indices', TensorProto.INT64, [0], [])])
        network = ns.Network.from_onnx(self.path, inputs={'x': ()})
        self.assertEqual(tuple(network.outputs), ('flag', 'float_output', 'indices'))
        flag, number, indices = network(ns.Tensor('x', shape=()))
        self.assertEqual((flag.sort, flag.shape), ('Bool', ()))
        self.assertEqual((number.sort, number.shape), ('Real', ()))
        self.assertEqual(network.outputs['indices'].dtype, 'int64')
        self.assertEqual(indices.shape, (0,))

    def test_named_inputs_reorder_and_exclude_initializers(self):
        # Bind named inputs in model order while omitting initializer-backed input declarations.
        self.save([helper.make_node('MatMul', ['a', 'b'], ['result'])],
                  [self.port('a', [2, 3]), self.port('b', [3, 4]), self.port('weight', [1])],
                  [self.port('result', None)], [helper.make_tensor('weight', TensorProto.FLOAT, [1], [1.])])
        network = ns.Network.from_onnx(self.path, inputs={'b': (3, 4), 'a': (2, 3)})
        self.assertEqual(tuple(network.inputs), ('a', 'b'))
        self.assertEqual(network.outputs['result'].shape, (2, 4))

    def test_static_dimensions_and_shared_symbols_are_validated(self):
        # Reject incompatible ranks, fixed dimensions and inconsistent uses of one symbolic dimension.
        self.save([helper.make_node('Add', ['a', 'b'], ['result'])],
                  [self.port('a', ['batch', 3]), self.port('b', ['batch', 3])], [self.port('result', None)])
        for inputs in ({'a': (2, 4), 'b': (2, 3)}, {'a': (2, 3), 'b': (3, 3)},
                       {'a': (3,), 'b': (2, 3)}, {'a': (2, 3)}):
            with self.assertRaises(ValueError):
                ns.Network.from_onnx(self.path, inputs=inputs)

    def test_input_types_are_preserved_and_checked(self):
        # Require compatible explicit input types and keep abstract real inputs for floating models.
        self.save([helper.make_node('Identity', ['x'], ['out'])],
                  [self.port('x', [2])], [self.port('out', None)])
        for dtype in ('bool', 'int64', 'float64'):
            with self.assertRaises(TypeError):
                ns.Network.from_onnx(self.path, inputs={'x': ns.Port((2,), dtype)})
        self.assertEqual(ns.Network.from_onnx(self.path, inputs={'x': (2,)}).outputs['out'].dtype, 'float32')
        self.save([helper.make_node('Identity', ['x'], ['out'])],
                  [self.port('x', [2], TensorProto.INT64)], [self.port('out', None, TensorProto.INT64)])
        with self.assertRaises(TypeError):
            ns.Network.from_onnx(self.path, inputs={'x': (2,)})
        network = ns.Network.from_onnx(self.path, inputs={'x': ns.Port((2,), 'int64')})
        self.assertEqual(network(ns.Tensor('x', shape=(2,), dtype='int64')).shape, (2,))
        self.assertEqual(network.outputs['out'].dtype, 'int64')

    def test_mixed_input_names_and_aliases_are_rejected(self):
        # Prevent a partially named signature from silently binding an apparent named input to another port.
        self.save([helper.make_node('MatMul', ['a', 'b'], ['out'])],
                  [self.port('a', [2, 3]), self.port('b', [3, 4])], [self.port('out', None)])
        with self.assertRaisesRegex(ValueError, 'not a mixture'):
            ns.Network.from_onnx(self.path, inputs={'b': (2, 3), 'other': (3, 4)})
        network = ns.Network.from_onnx(self.path, inputs={'left': (2, 3), 'right': (3, 4)})
        self.assertEqual(tuple(network.inputs), ('left', 'right'))
        self.assertEqual(network.outputs['out'].shape, (2, 4))

    def test_value_dependent_output_is_not_guessed(self):
        # Reject unresolved NonZero output size instead of treating one probe's result as a fixed signature.
        self.save([helper.make_node('NonZero', ['x'], ['indices'])], [self.port('x', [4])],
                  [self.port('indices', None, TensorProto.INT64)])
        with self.assertRaisesRegex(ValueError, 'Cannot infer a fixed shape'):
            ns.Network.from_onnx(self.path, inputs={'x': (4,)})

    def test_explicit_outputs_remain_available(self):
        # Preserve explicit symbolic declarations without eagerly opening their model source.
        network = ns.Network.from_onnx(self.path, inputs={'x': (1, 3)}, outputs={'scores': (1, 2)})
        self.assertEqual(network.outputs['scores'].shape, (1, 2))

    def test_inferred_ports_reach_shared_cuda_core(self):
        # Lower an inferred dynamic-batch network and execute its existing registered bound operators.
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required.')
        self.save([helper.make_node('Flatten', ['x'], ['flat'], axis=1),
                   helper.make_node('Relu', ['flat'], ['scores'])],
                  [self.port('x', ['batch', 2, 3])], [self.port('scores', None)])
        network = ns.Network.from_onnx(self.path, inputs={'image': (2, 2, 3)})
        x = ns.Tensor('x', shape=(2, 2, 3))
        scores = network(x)
        inputs = {'x': Bounds(-torch.ones(1, 2, 2, 3, device='cuda'), torch.ones(1, 2, 2, 3, device='cuda'))}
        specification = ns.Specification(ns.All(scores >= 0))
        compiled = lower(specification, inputs)
        bounds = propagate(compiled.graph, inputs)[compiled.expressions[id(scores)]]
        self.assertEqual(bounds.lower.shape, (1, 2, 6))
        torch.testing.assert_close(bounds.lower, torch.zeros_like(bounds.lower))
        torch.testing.assert_close(bounds.upper, torch.ones_like(bounds.upper))
