from pathlib import Path
import unittest

import neuralsat as ns


class SolverTests(unittest.TestCase):
    # Group regression checks for solver behavior.
    def test_direct_assertions_and_immutable_snapshot(self):
        # Check direct assertions and immutable snapshot.
        x = ns.Tensor('x', shape=())
        solver = ns.Solver(timeout=300)
        solver.add(x >= 0, x <= 1)
        snapshot = solver.specification
        solver.add(x < 1)
        self.assertEqual(len(solver.assertions), 3)
        self.assertEqual(len(snapshot.assertions), 2)
        self.assertTrue(snapshot.evaluate({'x': 1}))
        self.assertFalse(solver.specification.evaluate({'x': 1}))

    def test_add_is_atomic(self):
        # Check add is atomic.
        x = ns.Tensor('x', shape=())
        solver = ns.Solver()
        solver.add(x >= 0)
        with self.assertRaises(TypeError):
            solver.add(x <= 1, x + 1)
        self.assertEqual(len(solver.assertions), 1)
        with self.assertRaises(ValueError):
            solver.add(ns.Tensor('new', shape=()) >= 0, ns.Tensor('x', shape=()) <= 1)
        self.assertEqual(set(solver.specification.symbols), {'x'})
        with self.assertRaises(ValueError):
            solver.add(ns.Tensor('z', shape=()) >= 0, ns.Tensor('z', shape=()) <= 1)
        self.assertEqual(len(solver.assertions), 1)

    def test_scopes_restore_assertions_and_symbol_identity(self):
        # Check scopes restore assertions and symbol identity.
        x = ns.Tensor('x', shape=())
        solver = ns.Solver()
        solver.add(x >= 0)
        solver.push()
        solver.add(ns.Tensor('z', shape=()) >= 0)
        solver.push()
        solver.add(x <= 1)
        solver.pop(0)
        self.assertEqual(len(solver.assertions), 3)
        with self.assertRaises(ValueError):
            solver.pop(3)
        solver.pop(2)
        self.assertEqual(len(solver.assertions), 1)
        solver.add(ns.Tensor('z', shape=()) <= 0)
        with self.assertRaises(ValueError):
            solver.add(ns.Tensor('x', shape=()) <= 1)

    def test_import_preserves_metadata_and_scope(self):
        # Check import preserves metadata and scope.
        path = Path(__file__).resolve().parents[3] / 'fixtures/vnnlib/robustness.vnnlib'
        network = None
        specification = ns.Specification.from_vnnlib(path, network=network)
        solver = ns.Solver()
        solver.push()
        solver.add(specification)
        snapshot = solver.specification
        self.assertIs(snapshot.imports[0], specification)
        self.assertIs(snapshot.imports[0].network, network)
        self.assertEqual(snapshot.imports[0].source, path)
        self.assertEqual(len(snapshot.assertions), len(specification.assertions))
        with self.assertRaisesRegex(NotImplementedError, 'Typed VNNLIB'):
            snapshot.evaluate({})
        solver.pop()
        self.assertEqual(solver.specification.imports, ())
        self.assertEqual(dict(solver.specification.symbols), {})

    def test_tensor_constraints_require_explicit_reduction(self):
        # Check tensor constraints require explicit reduction.
        x = ns.Tensor('x', shape=(3,))
        solver = ns.Solver()
        with self.assertRaisesRegex(TypeError, 'All or Any'):
            solver.add(x >= 0)
        solver.add(ns.Any(x >= 0))
        self.assertEqual(solver.assertions[0].operator, 'any')

    def test_timeout_and_no_fabricated_results(self):
        # Check timeout and no fabricated results.
        for timeout in (0, -1, True, float('inf'), float('nan')):
            with self.subTest(timeout=timeout), self.assertRaises(ValueError):
                ns.Solver(timeout=timeout)
        self.assertEqual(ns.Solver(timeout=0.5).timeout, 0.5)
        solver = ns.Solver()
        self.assertEqual(solver.check(), 'sat')
        self.assertEqual(solver.model(), {})


if __name__ == '__main__':
    unittest.main()
