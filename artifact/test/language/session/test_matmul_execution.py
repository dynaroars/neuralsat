from dataclasses import replace
import unittest
import neuralsat as ns
from neuralsat.settings import DEFAULTS


class MatMulExecutionTests(unittest.TestCase):
    # Validate matrix-vector classification predicates through the public solver.
    def test_competing_class_margin(self):
        # Reject a zero-sum coefficient row when the actual classification margin is positive.
        scores = ns.Tensor('scores', shape=(3,))
        for dtype in ('float32', 'float64'):
            for values, expected in (([3, 1, 0], 'unsat'), ([1, 3, 0], 'sat')):
                with self.subTest(dtype=dtype, values=values):
                    solver = ns.Solver(timeout=20, settings=replace(DEFAULTS, dtype=dtype))
                    solver.add(ns.In(scores, ns.Box(values, values)))
                    solver.add(ns.All(ns.MatMul([[1, -1, 0]], scores) <= 0))
                    self.assertEqual(solver.check(), expected)
                    if expected == 'sat':
                        witness = solver.model()['scores']
                        self.assertLessEqual((witness[0]-witness[1]).item(), 0)
