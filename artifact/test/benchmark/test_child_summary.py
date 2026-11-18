import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from artifact.benchmark.summarize_children import summarize


class ChildSummaryTests(unittest.TestCase):
    # Compare matched child bounds without rewarding larger already-proven margins.
    def test_open_bounds_and_lost_closures(self):
        # Keep zero margins unresolved and count a lost positive certificate independently of numerical tolerance.
        with TemporaryDirectory() as temporary:
            path = Path(temporary)/'children.tsv'
            with path.open('w', newline='') as stream:
                writer = csv.writer(stream, delimiter='\t')
                writer.writerow(('iteration', 'native_margin', 'reference_margin'))
                writer.writerows(((0, -2., -1.), (0, 1., 2.), (0, -1e-8, 1.), (1, 0., 0.)))
            rows = summarize(path, 1e-5)
            self.assertEqual(rows[0]['children'], 3)
            self.assertEqual(rows[0]['weaker_unresolved'], 1)
            self.assertEqual(rows[0]['lost_reference_closures'], 1)
            self.assertEqual(rows[1]['reference_unresolved'], 1)
            for tolerance in (-1., float('nan'), float('inf')):
                with self.assertRaises(ValueError):
                    summarize(path, tolerance)

    def test_nonfinite_margins_are_not_silently_accepted(self):
        # Reject nonfinite comparisons instead of hiding invalid certificates in aggregate counts.
        with TemporaryDirectory() as temporary:
            path = Path(temporary)/'children.tsv'
            for native, reference in (('nan', '-1'), ('-1', 'nan'), ('inf', '-1'), ('-1', '-inf')):
                path.write_text('iteration\tnative_margin\treference_margin\n0\t'+native+'\t'+reference+'\n')
                with self.assertRaises(ValueError):
                    summarize(path, 1e-5)
