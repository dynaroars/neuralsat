from fractions import Fraction
import unittest
import torch
import neuralsat as ns
from neuralsat.language.vnnlib.reader import read_vnnlib
from neuralsat.language.specification import Specification
from neuralsat.language.models.binding import bind, __ports as match_ports
from neuralsat.compiler.domains.inference import infer
from neuralsat.common.discovery import discover
from neuralsat.settings import DEFAULTS
from neuralsat.compiler.verification import lower_case


class LegacyTests(unittest.TestCase):
    # Verify legacy conversion preserves exact boundaries and binds outputs to an actual network.
    def test_long_literal_and_invalid_declarations(self):
        # Preserve every decimal digit and reject malformed or nested declarations.
        text = '(declare-const X_0 Real)(declare-const Y_0 Real)(assert (<= X_0 0.123456789012345678901234567890))'
        document = read_vnnlib(text)
        self.assertEqual(document.version, '1.0')
        self.assertEqual(document.assertions[0].operands[1].value, Fraction('0.123456789012345678901234567890'))
        for invalid in ('(declare-const', '(assert (<= (declare-const X_0 Real) X_0 1.0))(declare-const Y_0 Real)',
                        '(declare-const X_1 Real)(declare-const Y_0 Real)'):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                read_vnnlib(invalid)

    def test_bound_model_ports_and_absorbed_input_coordinates(self):
        # Bind flattened imported ports to shaped model tensors and remove only absorbed box predicates.
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required.')
        discover('neuralsat.compiler.lowering.handlers')
        text = '''(declare-const X_0 Real)(declare-const X_1 Real)(declare-const Y_0 Real)
        (assert (>= X_0 -1))(assert (<= X_0 1))(assert (>= X_1 2))(assert (<= X_1 3))
        (assert (<= Y_0 -10))'''
        document = read_vnnlib(text)
        model = torch.nn.Sequential(torch.nn.Linear(2, 1, bias=False)).cuda().double()
        with torch.no_grad():
            model[0].weight.fill_(1)
        network = ns.Network('sum', inputs={'input': (1, 2)}, outputs={'output': (1, 1)}, source=model)
        original = Specification(*document.assertions, symbols=document.symbols, declarations=document.declarations, network=network, version=document.version)
        specification = Specification(*bind(original, network))
        inputs = infer(specification, DEFAULTS)
        torch.testing.assert_close(inputs['N.X'].lower, torch.tensor([[[-1., 2.]]], device='cuda', dtype=torch.float64))
        problem = lower_case(specification, inputs, DEFAULTS)
        self.assertEqual(len(problem.predicates), 1)
        self.assertEqual(len(problem.input_checks), 2)
        self.assertFalse(all(check.check({'N.X': torch.tensor([[2., 1.]], device='cuda')}) for check in problem.input_checks))
        solver = ns.Solver(timeout=10)
        solver.add(original)
        self.assertEqual(solver.check(), 'unsat')

    def test_absorbed_strict_singleton_and_reverse_slice(self):
        # Prune an exact strict-empty singleton and infer reversed input-coordinate limits.
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required.')
        discover('neuralsat.compiler.lowering.handlers')
        x = ns.Tensor('x', shape=())
        solver = ns.Solver(timeout=10)
        solver.add(x >= 0, x <= 0, x > 0)
        self.assertEqual(solver.check(), 'unsat')
        vector = ns.Tensor('vector', shape=(2,))
        specification = Specification(ns.All(vector[::-1] >= torch.tensor([1., 2.])), ns.All(vector <= 3))
        inputs = infer(specification, DEFAULTS)
        torch.testing.assert_close(inputs['vector'].lower, torch.tensor([[2., 1.]], device='cuda', dtype=torch.float64))

    def test_broadcast_limits_and_empty_slices(self):
        # Intersect repeated broadcast coordinates and retain valid empty forward and reverse views.
        from neuralsat.compiler.domains.views import view
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required.')
        discover('neuralsat.compiler.lowering.handlers')
        x = ns.Tensor('x', shape=())
        specification = Specification(x >= 0, ns.All(x <= torch.tensor([2., 1.])))
        inputs = infer(specification, DEFAULTS)
        self.assertEqual(float(inputs['x'].upper[0]), 1.)
        vector = ns.Tensor('v', shape=(2,))
        self.assertEqual(view(vector[1:0])[1].numel(), 0)
        self.assertEqual(view(vector[0:1:-1])[1].numel(), 0)

    def test_explicit_port_mapping_and_typed_rejection(self):
        # Match explicit model port names independently of declaration order and reject typed execution.
        from dataclasses import replace
        from neuralsat.language.models.declaration import TensorDeclaration
        declarations = (TensorDeclaration('B', 'Real', (1,), 'Input', 'N', 'second'),
                        TensorDeclaration('A', 'Real', (1,), 'Input', 'N', 'first'))
        matched = match_ports(declarations, {'first': (1,), 'second': (1,)})
        self.assertEqual(tuple(value.name for value in matched), ('A', 'B'))
        with self.assertRaises(NotImplementedError):
            match_ports((replace(declarations[0], dtype='F32'),), {'second': (1,)})
