import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
import torch
from artifact.support.reference_alpha import capture, write


class ReferenceNetwork(dict):
    # Provide just the original network metadata accessed by the artifact observer.
    def __init__(self, source):
        # Expose a target shape and one optimizable source without evaluating a model.
        super().__init__(target=SimpleNamespace(output_shape=(2, 3, 4, 5)))
        self.perturbed_optimizable_activations = (source,)


class ReferenceAlphaTests(unittest.TestCase):
    # Check that alpha evidence captures actual layouts and appends root groups without duplicate headers.
    def test_sparse_layout_and_append(self):
        # Preserve sparse-map shapes and pair-specific patch membership using metadata alone.
        source = SimpleNamespace(name='relu', alpha_indices=(torch.tensor([1, 2]),),
            inputs=(SimpleNamespace(lower=torch.zeros(2, 7)),),
            alpha={'target': torch.zeros(2, 4, 2, 2)},
            alpha_lookup_idx={'target': torch.zeros(3, dtype=torch.long)},
            patch_size={'target': (3, 2, 4, 5, 1, 1, 1)})
        rows = capture(SimpleNamespace(net=ReferenceNetwork(source)), 0)
        self.assertEqual(rows[0]['alpha_shape'], (2, 4, 2, 2))
        self.assertEqual(rows[0]['alpha_numel'], 32)
        self.assertTrue(rows[0]['patch_path'])
        self.assertEqual(rows[0]['lookup_shape'], (3,))
        with TemporaryDirectory() as directory:
            path = Path(directory)/'network.reference20.tsv'
            self.assertGreaterEqual(write(path, rows, False), 0.)
            write(path, capture(SimpleNamespace(net=ReferenceNetwork(source)), 1), True)
            with path.with_suffix('.alpha.tsv').open() as stream:
                saved = list(csv.DictReader(stream, delimiter='\t'))
            self.assertEqual([row['root_group'] for row in saved], ['0', '1'])
