from fractions import Fraction
import unittest

import neuralsat as ns
from neuralsat.language.core.evaluation import evaluate


class CompositionTests(unittest.TestCase):
    # Group regression checks for composition behavior.
    def test_structural_detector_shares_call_and_preserves_symbolic_selection(self):
        # Check structural detector shares call and preserves symbolic selection.
        detector = ns.Network('detector', inputs={'image': (1, 3, 224, 224)},
                              outputs={'boxes': (1, 100, 4), 'scores': (1, 100)})
        image = ns.Tensor('image', shape=(1, 3, 224, 224))
        gain = ns.Tensor('gain', shape=())
        perturbed = ns.Clip(gain * image, lower=0, upper=1)
        boxes, scores = detector(perturbed)
        selected = ns.ArgMax(scores[0], tie_break='first')
        predicted = boxes[0, selected]
        overlap = ns.IoU(predicted, [40, 30, 120, 100], format='xyxy')
        solver = ns.Solver()
        self.assertEqual(solver.assertions, ())
        solver.add(gain >= 0.9, gain <= 1.1)
        solver.add(overlap < 0.5)
        self.assertEqual(overlap.shape, ())
        self.assertEqual(predicted.shape, (4,))
        self.assertIs(predicted.operands[1], selected)
        self.assertIs(dict(boxes.attributes)['call'], dict(scores.attributes)['call'])
        self.assertIs(boxes.operands[0], perturbed)
        self.assertEqual(set(solver.specification.symbols), {'image', 'gain'})

    def test_detection_input_constraints(self):
        # Check detection input constraints.
        detector = ns.Network('detector', inputs={'image': (1, 3, 224, 224)},
                              outputs={'boxes': (1, 100, 4), 'scores': (1, 100)})
        x = ns.Tensor('x', shape=(1, 3, 224, 224))
        boxes, scores = detector(x)
        selected = ns.ArgMax(scores[0], tie_break='first')
        overlap = ns.IoU(boxes[0, selected], [40, 30, 120, 100], format='xyxy')
        solver = ns.Solver()
        solver.add(ns.In(x, ns.Box(0, 1)))
        solver.add(overlap < 0.5)
        self.assertEqual(len(solver.assertions), 2)
        self.assertEqual(set(solver.specification.symbols), {'x'})

    def test_global_robustness_has_two_inputs_and_two_network_calls(self):
        # Check global robustness has two inputs and two network calls.
        classifier = ns.Network('classifier', inputs={'image': (1, 3, 32, 32)}, outputs={'scores': (1, 2)})
        x = ns.Tensor('x', shape=(1, 3, 32, 32))
        z = ns.Tensor('z', shape=x.shape)
        scores_x, scores_z = classifier(x), classifier(z)
        solver = ns.Solver()
        solver.add(ns.In(x, ns.Box(0, 1)), ns.In(z, ns.Box(0, 1)))
        solver.add(ns.All(ns.Abs(x - z) <= 0.03))
        solver.add(scores_x[0, 0] >= scores_x[0, 1] + 0.1)
        solver.add(scores_z[0, 1] >= scores_z[0, 0])
        self.assertEqual(set(solver.specification.symbols), {'x', 'z'})
        self.assertIsNot(dict(scores_x.attributes)['call'], dict(scores_z.attributes)['call'])
        self.assertIs(dict(scores_x.attributes)['network'], dict(scores_z.attributes)['network'])
        self.assertEqual(len(solver.assertions), 5)

    def test_large_competitor_set_is_one_symbolic_reduction(self):
        # Check large competitor set is one symbolic reduction.
        classifier = ns.Network('classifier', inputs={'x': (1, 2)}, outputs={'scores': (1, 100000)})
        x = ns.Tensor('x', shape=(1, 2))
        scores = classifier(x)
        for label in (0, 49999, 99999):
            with self.subTest(label=label):
                competitors = ns.Concat(scores[0, :label], scores[0, label + 1:])
                solver = ns.Solver()
                solver.add(ns.Any(competitors >= scores[0, label]))
                self.assertEqual(competitors.shape, (99999,))
                self.assertEqual(len(competitors.operands), 2)
                self.assertEqual(solver.assertions[0].operator, 'any')

    def test_clip_is_exact_scalar_composition(self):
        # Check clip is exact scalar composition.
        gain = ns.Tensor('gain', shape=())
        clipped = ns.Clip(gain, lower=0, upper=1)
        for value, expected in ((-1, 0), (Fraction(1, 3), Fraction(1, 3)), (2, 1)):
            self.assertEqual(evaluate(clipped, {'gain': value}), expected)


if __name__ == '__main__':
    unittest.main()
