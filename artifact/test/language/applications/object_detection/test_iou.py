import unittest
import torch

import neuralsat as ns
from artifact.support.geometry_evaluation import evaluate


class DetectionMarginTests(unittest.TestCase):
    # Group regression checks for detection margin behavior.
    def setUp(self):
        # Create the fixtures and execution settings used by this group of regression tests.
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is required.')
        self.boxes = ns.Tensor('boxes', shape=(1, 3, 4))
        self.scores = ns.Tensor('scores', shape=(1, 3))
        self.reference = [0, 0, 2, 2]
        self.values = {'boxes': torch.tensor([[[0, 0, 2, 2], [3, 3, 4, 4], [0, 0, 1, 2]]],
                                             device='cuda', dtype=torch.float64)}

    def test_margin_matches_iou_threshold_including_equality(self):
        # Check margin matches iou threshold including equality.
        margin = ns.IoUMargin(self.boxes[0], self.reference, threshold=0.5)
        iou = ns.IoU(self.boxes[0], self.reference)
        actual = evaluate(margin, self.values)
        expected = torch.tensor([2, -2.5, 0], dtype=torch.float64, device='cuda')
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(evaluate(iou, self.values),
                                   torch.tensor([1, 0, 0.5], dtype=torch.float64, device='cuda'), rtol=0, atol=0)
        self.assertTrue(torch.equal(actual < 0, evaluate(iou < 0.5, self.values)))

    def test_candidate_conditions_exclude_losing_bad_boxes_and_cover_ties(self):
        # Check candidate conditions exclude losing bad boxes and cover ties.
        difference = self.scores[0, :, None] - self.scores[0, None, :]
        wins = ns.All(difference >= 0, axis=-1)
        margin = ns.IoUMargin(self.boxes[0], self.reference, threshold=0.5)
        violation = ns.Any(ns.And(wins, margin < 0))
        for scores, expected in (([3, 2, 1], False), ([2, 3, 1], True),
                                 ([3, 3, 1], True), ([1, 2, 3], False)):
            with self.subTest(scores=scores):
                self.values['scores'] = torch.tensor([scores], dtype=torch.float64, device='cuda')
                self.assertEqual(evaluate(violation, self.values).item(), expected)

    def test_coordinate_formats_and_broadcasting(self):
        # Check coordinate formats and broadcasting.
        for format, box, reference in (
            ('xyxy', [1, 1, 3, 3], [1, 1, 3, 3]),
            ('xywh', [1, 1, 2, 2], [1, 1, 2, 2]),
            ('cxcywh', [2, 2, 2, 2], [2, 2, 2, 2]),
        ):
            with self.subTest(format=format):
                margin = ns.IoUMargin([[box, box]], reference, threshold=0.5, format=format)
                torch.testing.assert_close(evaluate(margin, {}),
                                           torch.full((1, 2), 2., dtype=torch.float64, device='cuda'), rtol=0, atol=0)

    def test_zero_union_keeps_distinct_margin_and_iou_meanings(self):
        # Check zero union keeps distinct margin and iou meanings.
        box = [0, 0, 0, 0]
        self.assertEqual(evaluate(ns.IoUMargin(box, box, threshold=0.5), {}).item(), 0)
        self.assertEqual(evaluate(ns.IoU(box, box), {}).item(), 0)
        with self.assertRaises(TypeError):
            ns.IoUMargin(box, box, threshold=True)


if __name__ == '__main__':
    unittest.main()
