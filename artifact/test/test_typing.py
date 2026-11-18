import unittest
from beartype.roar import BeartypeCallHintParamViolation

import neuralsat as ns
from neuralsat.abstraction.bounding.intervals.bounds import Bounds
from neuralsat.abstraction.representation.graph.structure import Graph
from neuralsat.abstraction.operators.activation import Exp
from neuralsat.compiler import lower
from neuralsat.settings import Settings


class TypeCheckingTests(unittest.TestCase):
    # Group regression checks for type checking behavior.
    def test_constructors_check_annotations(self):
        # Check constructors check annotations.
        with self.assertRaises(BeartypeCallHintParamViolation):
            Settings(device=1)
        with self.assertRaises(BeartypeCallHintParamViolation):
            ns.Port(shape=[1, 3])
        with self.assertRaises(BeartypeCallHintParamViolation):
            Graph(inputs=['x'], nodes=())
        with self.assertRaises(BeartypeCallHintParamViolation):
            Bounds(lower=[0.0], upper=[1.0])

    def test_operator_and_compiler_boundaries_check_annotations(self):
        # Check operator and compiler boundaries check annotations.
        with self.assertRaises(BeartypeCallHintParamViolation):
            Exp().interval((0.0, 1.0))
        with self.assertRaises(BeartypeCallHintParamViolation):
            Exp().backward(None, (), None)
        with self.assertRaises(BeartypeCallHintParamViolation):
            lower(True, {})
