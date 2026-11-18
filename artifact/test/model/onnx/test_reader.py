from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import onnx
from onnx import helper, TensorProto
import torch
from artifact.support.extensions import Difference, DifferenceLayer
from neuralsat.abstraction import Bounds, BoundState, backward, propagate
from neuralsat.abstraction.operators import from_module
from neuralsat.model import load_onnx
from neuralsat.settings import DEFAULTS


def port(name, shape):
    # Construct an ONNX port declaration for the importer test graph.
    return helper.make_tensor_value_info(name, TensorProto.DOUBLE, shape)


class ReaderTests(unittest.TestCase):
    # Group regression checks for reader behavior.
    def setUp(self):
        # Create the fixtures and execution settings used by this group of regression tests.
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is required.')
        torch.manual_seed(DEFAULTS.test_seed)
        self.options = {'device': DEFAULTS.device, 'dtype': getattr(torch, DEFAULTS.dtype)}
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)

    def load(self, nodes, inputs, outputs, initializers=(), domains=()):
        # Write and import the temporary ONNX graph using the test's configured settings.
        graph = helper.make_graph(nodes, 'graph', inputs, outputs, initializer=initializers)
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 18), *domains])
        path = Path(self.directory.name)/'model.onnx'
        onnx.save(model, path)
        return load_onnx(path)

    def test_multiple_inputs_branches_joins_outputs_and_unsorted_nodes(self):
        # Check multiple inputs branches joins outputs and unsorted nodes.
        nodes = [helper.make_node('Relu', ['sum'], ['out']),
                 helper.make_node('Add', ['left', 'right'], ['joined']),
                 helper.make_node('Add', ['joined', 'y'], ['sum']),
                 helper.make_node('Split', ['x'], ['left', 'right'], axis=1, num_outputs=2)]
        loaded = self.load(nodes, [port('x', [2, 4]), port('y', [2, 2])],
                           [port('out', [2, 2]), port('left', [2, 2])])
        x, y = torch.randn(3, 2, 4, **self.options), torch.randn(3, 2, 2, **self.options)
        intervals = {'x': Bounds(x, x+0.2), 'y': Bounds(y, y+0.3)}
        values = propagate(loaded.graph, intervals)
        objective = torch.randn(3, 5, 2, 2, **self.options)
        bound = backward(loaded.graph, values, {'out': objective, 'left': -objective}, BoundState()).lower
        for _ in range(5):
            a, b = x+torch.rand_like(x)*0.2, y+torch.rand_like(y)*0.3
            out, left = torch.vmap(loaded.model)(a, b)
            torch.testing.assert_close(out, (a[..., :2]+a[..., 2:]+b).relu())
            actual = ((out-left)[:, None]*objective).flatten(2).sum(-1)
            self.assertTrue((actual >= bound-DEFAULTS.test_tolerance).all())
        self.assertEqual(loaded.inputs['x'], (2, 4))

    def test_new_handler_and_operator_work_without_driver_changes(self):
        # Check new handler and operator work without driver changes.
        loaded = self.load([helper.make_node('Difference', ['x', 'y'], ['out'], domain='artifact.extension')],
                           [port('x', [2, 3]), port('y', [2, 3])], [port('out', [2, 3])],
                           domains=[helper.make_opsetid('artifact.extension', 1)])
        self.assertIsInstance(from_module(DifferenceLayer()), Difference)
        x, y = torch.randn(4, 2, 3, **self.options), torch.randn(4, 2, 3, **self.options)
        bounds = {'x': Bounds(x, x+1), 'y': Bounds(y, y+2)}
        values = propagate(loaded.graph, bounds)
        torch.testing.assert_close(values['out'].lower, x-y-2)
        wedge = torch.randn(4, 5, 2, 3, **self.options)
        result = backward(loaded.graph, values, {'out': wedge}, BoundState())
        torch.testing.assert_close(result.lower, values['out'].minimum(wedge))
        torch.testing.assert_close(torch.vmap(loaded.model)(x, y), x-y)

    def test_integer_constants_retain_precision_and_scalar_broadcasting(self):
        # Check integer constants retain precision and scalar broadcasting.
        exact = 2**60+1
        constant = helper.make_tensor('integer', TensorProto.INT64, [1], [exact])
        loaded = self.load([helper.make_node('Add', ['x', 'scalar'], ['out'])],
                           [port('x', [2, 3]), port('scalar', [])],
                           [port('out', [2, 3]), helper.make_tensor_value_info('integer', TensorProto.INT64, [1])],
                           [constant])
        x, scalar = torch.randn(4, 2, 3, **self.options), torch.randn(4, **self.options)
        out, integer = torch.vmap(loaded.model)(x, scalar)
        self.assertEqual(integer[0, 0].item(), exact)
        values = propagate(loaded.graph, {'x': Bounds(x, x), 'scalar': Bounds(scalar, scalar)})
        wedge = torch.randn(4, 5, 2, 3, **self.options)
        bound = backward(loaded.graph, values, {'out': wedge}, BoundState()).lower
        torch.testing.assert_close(out, x+scalar[:, None, None])
        torch.testing.assert_close(bound, (out[:, None]*wedge).flatten(2).sum(-1))

    def test_graph_errors_are_reported_before_execution(self):
        # Check graph errors are reported before execution.
        cases = ([helper.make_node('Identity', ['missing'], ['out'])],
                 [helper.make_node('Identity', ['b'], ['a']), helper.make_node('Identity', ['a'], ['b'])],
                 [helper.make_node('Identity', ['x'], ['out']), helper.make_node('Identity', ['x'], ['out'])])
        for nodes in cases:
            with self.subTest(nodes=len(nodes)), self.assertRaises(ValueError):
                self.load(nodes, [port('x', [2, 3])], [port('out', [2, 3])])

    def test_domains_versions_and_constant_shapes_are_resolved(self):
        # Check domains versions and constant shapes are resolved.
        with self.assertRaises(NotImplementedError):
            self.load([helper.make_node('Difference', ['x', 'x'], ['out'], domain='artifact.extension')],
                      [port('x', [2, 3])], [port('out', [2, 3])],
                      domains=[helper.make_opsetid('artifact.extension', 2)])
        shape = helper.make_tensor('shape', TensorProto.INT64, [2], [0, -1])
        loaded = self.load([helper.make_node('Reshape', ['x', 'shape'], ['out'])],
                           [port('x', [2, 3, 4])], [port('out', [2, 12])], [shape])
        point = torch.randn(3, 2, 3, 4, **self.options)
        torch.testing.assert_close(torch.vmap(loaded.model)(point), point.reshape(3, 2, 12))

    def test_constant_only_nodes_and_direct_input_outputs(self):
        # Check constant only nodes and direct input outputs.
        first = helper.make_tensor('first', TensorProto.DOUBLE, [1], [2.])
        second = helper.make_tensor('second', TensorProto.DOUBLE, [1], [3.])
        loaded = self.load([helper.make_node('Add', ['first', 'second'], ['sum'])],
                           [port('x', [])], [port('sum', [1]), port('x', [])], [first, second])
        point = torch.randn(4, **self.options)
        value, original = torch.vmap(loaded.model)(point)
        torch.testing.assert_close(original, point)
        torch.testing.assert_close(value, torch.full((4, 1), 5., **self.options))
        values = propagate(loaded.graph, {'x': Bounds(point, point)})
        result = backward(loaded.graph, values, {'sum': torch.ones(4, 1, 1, **self.options)}, BoundState())
        torch.testing.assert_close(result.lower, torch.full((4, 1), 5., **self.options))

    def test_inputless_constant_graph(self):
        # Check inputless constant graph.
        constant = helper.make_tensor('value', TensorProto.DOUBLE, [1], [2.])
        loaded = self.load([], [], [port('value', [1])], [constant])
        torch.testing.assert_close(loaded.model(), torch.tensor([2.], **self.options))
        values = propagate(loaded.graph, {})
        result = backward(loaded.graph, values, {'value': torch.ones(1, 1, 1, **self.options)}, BoundState())
        torch.testing.assert_close(result.lower, torch.tensor([[2.]], **self.options))

    def test_symbolic_and_constant_transpose(self):
        # Match permuted concrete values and interval endpoints without building dense Jacobians.
        weight = helper.make_tensor('weight', TensorProto.DOUBLE, [2, 3], list(range(6)))
        nodes = [helper.make_node('Transpose', ['x'], ['out'], perm=[1, 0]),
                 helper.make_node('Transpose', ['weight'], ['permuted'])]
        loaded = self.load(nodes, [port('x', [2, 3])], [port('out', [3, 2]), port('permuted', [3, 2])], [weight])
        lower = torch.randn(4, 2, 3, **self.options)
        values = propagate(loaded.graph, {'x': Bounds(lower, lower+1)})
        torch.testing.assert_close(values['out'].lower, lower.transpose(-1, -2))
        torch.testing.assert_close(values['out'].upper, (lower+1).transpose(-1, -2))
        out, constant = loaded.model(lower[0])
        torch.testing.assert_close(out, lower[0].T)
        torch.testing.assert_close(constant, torch.arange(6, **self.options).reshape(2, 3).T)

    def test_broadcast_subtraction_and_fixed_division(self):
        # Check image preprocessing with signed broadcast denominators across independent model batches.
        offset = helper.make_tensor('offset', TensorProto.DOUBLE, [2, 1, 1], [1., 2.])
        scale = helper.make_tensor('scale', TensorProto.DOUBLE, [2, 1, 1], [2., -3.])
        nodes = [helper.make_node('Sub', ['x', 'offset'], ['centered']),
                 helper.make_node('Div', ['centered', 'scale'], ['out'])]
        loaded = self.load(nodes, [port('x', [1, 2, 3, 3])], [port('out', [1, 2, 3, 3])], [offset, scale])
        lower = torch.randn(4, 1, 2, 3, 3, **self.options)
        values = propagate(loaded.graph, {'x': Bounds(lower, lower+1)})
        point = lower+.25
        actual = torch.vmap(loaded.model)(point)
        self.assertTrue((actual >= values['out'].lower-DEFAULTS.test_tolerance).all())
        self.assertTrue((actual <= values['out'].upper+DEFAULTS.test_tolerance).all())
        objective = torch.randn(4, 2, 1, 2, 3, 3, **self.options)
        result = backward(loaded.graph, values, {'out': objective}, BoundState()).lower
        self.assertTrue((((actual[:, None]*objective).flatten(2).sum(-1)) >= result-DEFAULTS.test_tolerance).all())

    def test_gemm_transposed_input_bound(self):
        # Compare both input-transpose conventions with concrete matrix products and exact affine minima.
        for transposed in (0, 1):
            weight = helper.make_tensor('weight', TensorProto.DOUBLE, [3, 2], [1., -2., 3., 4., -5., 6.])
            bias = helper.make_tensor('bias', TensorProto.DOUBLE, [2], [.25, -.5])
            shape = (2, 3) if not transposed else (3, 2)
            node = helper.make_node('Gemm', ['x', 'weight', 'bias'], ['out'], transA=transposed, alpha=.5, beta=2.)
            loaded = self.load([node], [port('x', shape)], [port('out', [2, 2])], [weight, bias])
            lower = torch.randn(4, *shape, **self.options)
            values = propagate(loaded.graph, {'x': Bounds(lower, lower+1)})
            wedge = torch.randn(4, 3, 2, 2, **self.options)
            result = backward(loaded.graph, values, {'out': wedge}, BoundState())
            parameter = lower.detach().requires_grad_()
            output = torch.vmap(loaded.model)(parameter)
            gradients = torch.autograd.grad(output, parameter, wedge.transpose(0, 1), is_grads_batched=True)[0].transpose(0, 1)
            expected_bias = (wedge*torch.tensor([.5, -1.], **self.options)).flatten(2).sum(-1)
            expected = (gradients.clamp(min=0)*lower[:, None]+gradients.clamp(max=0)*(lower[:, None]+1)).flatten(2).sum(-1)+expected_bias
            torch.testing.assert_close(result.lower, expected)
