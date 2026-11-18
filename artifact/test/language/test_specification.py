from dataclasses import FrozenInstanceError
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
import gzip
import unittest

import neuralsat as ns
from neuralsat.language.core.evaluation import evaluate


FIXTURES = Path(__file__).resolve().parents[2] / 'fixtures/vnnlib'


class SpecificationTests(unittest.TestCase):
    # Group regression checks for specification behavior.
    def test_file_preserves_disjunction_and_boundary(self):
        # Check file preserves disjunction and boundary.
        spec = ns.Specification.from_vnnlib(FIXTURES / 'robustness.vnnlib')
        values = {'N.X[0]': Fraction(1, 10), 'N.X[1]': 0, 'N.Y[0]': 1, 'N.Y[1]': 1, 'N.Y[2]': 0}
        self.assertTrue(evaluate(spec.formula, values))
        values['N.X[0]'] = Fraction(1, 10) - Fraction(1, 10**30)
        self.assertFalse(evaluate(spec.formula, values))
        self.assertEqual(spec.assertions[-1].operator, 'or')
        self.assertEqual(len(spec.assertions[-1].operands), 2)
        self.assertEqual(spec.version, '2.0')

    def test_tautology_does_not_remove_input_constraints(self):
        # Check tautology does not remove input constraints.
        x = ns.Expression('symbol', value='x')
        y = ns.Expression('symbol', value='y')
        spec = ns.Specification(x >= 0, x <= 1, y <= y)
        self.assertTrue(spec.evaluate({'x': 0, 'y': 7}))
        self.assertFalse(spec.evaluate({'x': -1, 'y': 7}))
        self.assertFalse(ns.Specification(ns.Not(y <= y)).evaluate({'y': 7}))

    def test_empty_and_false_specifications(self):
        # Check empty and false specifications.
        self.assertTrue(ns.Specification().evaluate({}))
        self.assertFalse(ns.Specification(False).evaluate({}))
        self.assertFalse(ns.Specification(ns.Or()).evaluate({}))

    def test_network_binding_is_retained_without_execution(self):
        # Check network binding is retained without execution.
        network = object()
        spec = ns.Specification.from_vnnlib(FIXTURES / 'robustness.vnnlib', network=network)
        self.assertIs(spec.network, network)
        self.assertEqual(spec.source, FIXTURES / 'robustness.vnnlib')

    def test_immutable_snapshot_of_declarations(self):
        # Check immutable snapshot of declarations.
        x = ns.Expression('symbol', value='x')
        symbols = {'x': x}
        spec = ns.Specification(x >= 0, symbols=symbols)
        symbols.clear()
        self.assertIs(spec.symbols['x'], x)
        with self.assertRaises(TypeError):
            spec.symbols['other'] = x
        with self.assertRaises(FrozenInstanceError):
            spec.assertions = ()

    def test_rejects_ambiguous_symbol_identity(self):
        # Check rejects ambiguous symbol identity.
        x = ns.Expression('symbol', value='x')
        other = ns.Expression('symbol', value='x')
        with self.assertRaisesRegex(ValueError, 'Distinct symbols'):
            ns.Specification(x >= 0, other <= 1)

    def test_rejects_arithmetic_assertions_and_truth_coercion(self):
        # Check rejects arithmetic assertions and truth coercion.
        x = ns.Expression('symbol', value='x')
        with self.assertRaises(TypeError):
            ns.Specification(x + 1)
        with self.assertRaises(TypeError):
            bool(ns.Specification(True))
        with self.assertRaises(TypeError):
            bool(x >= 0)

    def test_gzip_input(self):
        # Check gzip input.
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'spec.vnnlib.gz'
            with gzip.open(path, 'wt') as stream:
                stream.write((FIXTURES / 'robustness.vnnlib').read_text())
            self.assertEqual(len(ns.Specification.from_vnnlib(path).assertions), 5)

    def test_scalar_assignments_are_not_network_witness_validation(self):
        # Check scalar assignments are not network witness validation.
        spec = ns.Specification.from_vnnlib(FIXTURES / 'robustness.vnnlib')
        with self.assertRaisesRegex(NotImplementedError, 'Typed VNNLIB evaluation'):
            spec.evaluate({'X_0': 0, 'X_1': 0})


if __name__ == '__main__':
    unittest.main()
