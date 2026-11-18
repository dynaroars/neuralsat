import unittest
import torch
import neuralsat as ns
from neuralsat.abstraction.bounding.intervals.bounds import Bounds
from neuralsat.compiler.domains.views import predicate


class InputCacheCudaTests(unittest.TestCase):
    # Check mutation of host coordinate metadata after its working copy has reached the GPU.
    def test_changed_indices_replace_device_copy(self):
        # Refresh only the changed GPU index copy and preserve the immutable rounded endpoints.
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required.')
        x = ns.Tensor('x', shape=(2,))
        check = predicate(x[0] >= 1)
        point = torch.tensor([[0., 2.]], device='cuda')
        inputs = {'x': Bounds(point, point)}
        before = check.working(point)
        self.assertFalse(bool(check.possible(inputs).item()))
        check.indices.fill_(1)
        after = check.working(point)
        self.assertNotEqual(before[0].data_ptr(), after[0].data_ptr())
        self.assertEqual(before[1].data_ptr(), after[1].data_ptr())
        self.assertEqual(len(check.limits), 1)
        self.assertTrue(bool(check.possible(inputs).item()))
