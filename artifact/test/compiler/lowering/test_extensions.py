from fractions import Fraction
import unittest
import torch
import neuralsat as ns
from artifact.support.extensions import Difference
from neuralsat.abstraction import Bounds, BoundState, backward, propagate
from neuralsat.compiler import lower
from neuralsat.compiler.lowering.registry import numeric
from neuralsat.language.core.expression import operation
from neuralsat.language.core.evaluation import evaluate
from neuralsat.language.core.scalar import Apply, Scalar
from neuralsat.language.core.schema import Operation, operations
from neuralsat.language.core.validation import Arity, Elementwise
from neuralsat.settings import DEFAULTS
import operator

operations.register('artifact_difference')(
    Operation('Real', Elementwise(Arity(2, 2), 'Real', 'Real'), Scalar(Apply(operator.sub))))


@numeric.register('artifact_difference')
def difference(builder, expression):
    # Translate the example subtraction operation through the extension registry.
    return builder.append(expression, Difference(), tuple(builder.numeric(value) for value in expression.operands))


class CompilerExtensionTests(unittest.TestCase):
    # Group regression checks for compiler extension behavior.
    def test_extension_constructs_and_evaluates_without_driver_changes(self):
        # Check extension constructs and evaluates without driver changes.
        x = ns.Expression('symbol', value='x')
        expression = operation('artifact_difference', x, ns.Literal('0.1'))
        self.assertEqual(evaluate(expression, {'x': Fraction(1, 3)}), Fraction(7, 30))
        with self.assertRaises(ValueError):
            operation('artifact_difference', x)

    def test_extension_lowers_through_shared_abstraction(self):
        # Check extension lowers through shared abstraction.
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is required.')
        options = {'device': DEFAULTS.device, 'dtype': getattr(torch, DEFAULTS.dtype)}
        x, y = ns.Tensor('x', shape=(2, 3)), ns.Tensor('y', shape=(2, 3))
        expression = operation('artifact_difference', x, y)
        specification = ns.Specification(ns.All(expression >= 0))
        left, right = torch.ones(4, 2, 3, **options), torch.zeros(4, 2, 3, **options)
        compiled = lower(specification, {'x': Bounds(left, left), 'y': Bounds(right, right)})
        values = propagate(compiled.graph, compiled.inputs)
        name = compiled.expressions[id(expression)]
        wedge = torch.ones(4, 1, 2, 3, **options)
        result = backward(compiled.graph, values, {name: wedge}, BoundState())
        torch.testing.assert_close(result.lower, torch.full((4, 1), 6., **options))
        self.assertIs(compiled.original, specification)
