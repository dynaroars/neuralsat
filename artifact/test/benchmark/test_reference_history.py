import unittest
from dataclasses import replace
import torch
from neuralsat.settings import DEFAULTS
from neuralsat.abstraction import Bounds
from neuralsat.abstraction.representation.state.cache import BoundCache
from neuralsat.abstraction.constraints.affine.splits import initialize
from neuralsat.search.domains.batch import DomainBatch
from artifact.support.reference_history import restore


class ReferenceHistoryTests(unittest.TestCase):
    # Check artifact reference history conversion independently of model inference or GPU execution.
    def test_layer_slots_and_warm_multipliers(self):
        # Preserve unequal parent depths while mapping reference positive splits to native negative inequalities.
        settings = replace(DEFAULTS, split_history_capacity=1)
        inputs = {'x': Bounds(torch.zeros(2, 1), torch.ones(2, 1))}
        cache = BoundCache()
        initialize(inputs, cache, settings)
        batch = DomainBatch.root(inputs, torch.zeros(2), cache, settings)
        histories = [{'a': ([2, 4], [1., -1.], [0., .25]), 'b': ([1], [-1.], [.5])},
                     {'a': ([], [], []), 'b': ([3], [1.], [0.])}]
        result = restore(batch, ('a', 'b'), histories, [{'a': [2., 3.], 'b': [4.]}, {'b': [5.]}])
        self.assertEqual(result.tensors['depth',].tolist(), [3, 1])
        self.assertEqual(result.cache.tensors['split', 'node'].tolist(), [[0, 0, 1, -1], [1, -1, -1, -1]])
        self.assertEqual(result.cache.tensors['split', 'sign'].tolist(), [[-1., 1., 1., 0.], [-1., 0., 0., 0.]])
        self.assertEqual(result.cache.tensors['beta', ('verification',), '__activation_splits'].tolist(), [[[2., 3., 4., 0.]], [[5., 0., 0., 0.]]])
        self.assertEqual(result.cache.tensors['split', 'point'][0].tolist(), [0., .25, .5, 0.])
        self.assertTrue(result.cache.tensors['refined',].all())
