from types import SimpleNamespace
import unittest
import torch
from artifact.support.fsb_trajectory import expand_alpha


class FSBAdapterTests(unittest.TestCase):
    # Check reference compressed feature parameters without starting a verifier or using GPU compute.
    def test_dense_feature_layout(self):
        # Preserve the objective and verification axes while adding the model sample axis.
        stored = torch.arange(48.).reshape(2, 2, 3, 4)
        result = expand_alpha(SimpleNamespace(alpha_indices=None), stored, (4,))
        torch.testing.assert_close(result[:, :, 0], stored[0].transpose(0, 1))

    def test_sparse_convolution_features(self):
        # Restore only the reference's union-unstable channel and spatial feature coordinates.
        indices = (torch.tensor([0, 1]), torch.tensor([1, 0]), torch.tensor([2, 1]))
        stored = torch.arange(24.).reshape(2, 2, 3, 2)
        result = expand_alpha(SimpleNamespace(alpha_indices=indices), stored, (2, 2, 3))
        self.assertEqual(result.shape, (3, 2, 1, 2, 2, 3))
        torch.testing.assert_close(result[:, :, 0, indices[0], indices[1], indices[2]], stored[0].transpose(0, 1))
        self.assertEqual(int(torch.count_nonzero(result[:, :, 0, 0, 0, 0])), 0)

    def test_reject_wrong_features(self):
        # Reject an incompatible shape instead of silently reshaping sparse parameters incorrectly.
        with self.assertRaises(ValueError):
            expand_alpha(SimpleNamespace(alpha_indices=None), torch.zeros(2, 1, 3, 4), (2, 2))
