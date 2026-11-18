from pathlib import Path
from dataclasses import replace
from tempfile import TemporaryDirectory
import unittest
from artifact.support.iteration_trace import Trace
from artifact.benchmark.iterations.reader import Point, Run, read
from artifact.benchmark.iterations.alignment import asof, by_iteration, row
from artifact.benchmark.iterations.summary import describe, performance
from artifact.benchmark.iterations.report import analyze


def point(event, iteration, splits, elapsed, pending, lower, duration=0.):
    # Construct a complete small trace event for deterministic CPU analysis tests.
    cells = dict.fromkeys(Trace.fields, '')
    cells.update(event=event, iteration=str(iteration), cumulative_picked=str(splits), cumulative_splits=str(splits),
                 cumulative_children=str(2*splits), pending=str(pending), queue_lower=str(lower),
                 root_elapsed_s='1', iteration_s=str(duration), elapsed_s=str(elapsed), total_elapsed_s=str(elapsed+1),
                 status='unsat' if event == 'final' and pending == 0 else '')
    return Point(cells)


def run(profile, points):
    # Associate controlled event values with one independently named benchmark profile.
    return Run('network', profile, Path(f'network.{profile}.tsv'), tuple(points), {})


class IterationAnalysisTests(unittest.TestCase):
    # Check alignment and reporting without running neural bounds or requiring GPU access.
    def setUp(self):
        # Create unequal work and timing trajectories with one completed and one unresolved run.
        self.reference = run('reference20', (point('root', 0, 0, 2, 2, -1),
            point('iteration', 1, 2, 4, 2, -.6, 2), point('final', 2, 4, 10, 1, -.2)))
        self.native = run('native20', (point('root', 0, 0, 1, 2, -.9),
            point('iteration', 1, 1, 3, 3, -.5, 2), point('iteration', 2, 3, 5, 0, float('inf'), 2),
            point('final', 2, 3, 6, 0, float('inf'))))

    def test_asof_has_gaps_and_never_extrapolates(self):
        # Preserve observed work gaps and stop time alignment at the earlier termination.
        timed = list(asof(self.reference, self.native, 'total_elapsed_s'))
        self.assertLessEqual(max(value[0] for value in timed), 7)
        self.assertIsNone(timed[0][1])
        work = list(asof(self.reference, self.native, 'cumulative_splits'))
        entry = next(value for value in work if value[0] == 2)
        aligned = row(self.reference, self.native, 'cumulative_splits', *entry, 1e-8)
        self.assertEqual(aligned['reference_axis_gap'], 0)
        self.assertEqual(aligned['native_axis_gap'], 1)
        self.assertFalse(aligned['matched_branch_states'])
        self.assertAlmostEqual(aligned['queue_lower_delta'], .1)

    def test_empty_queue_sentinel_is_not_a_bound_comparison(self):
        # Exclude a completed queue even if the legacy displayed bound is a finite synthetic value.
        empty = point('final', 2, 3, 6, 0, 1e-6)
        aligned = row(self.reference, self.native, 'iteration', 2, self.reference.final, empty, 1e-8)
        self.assertEqual(aligned['comparison'], 'empty_queue')
        self.assertIsNone(aligned['queue_lower_delta'])

    def test_iterations_and_throughput_exclude_final_duplicate(self):
        # Count completed iterations once and divide committed splits by the full BaB elapsed interval.
        summary = describe(self.native, 1e-8)
        self.assertEqual(summary['iterations'], 2)
        self.assertEqual(summary['iteration_p95_s'], 2)
        self.assertEqual(summary['maximum_pending'], 3)
        self.assertAlmostEqual(summary['splits_per_bab_second'], .6)
        joined = list(by_iteration(self.reference, self.native))
        self.assertEqual([value[0] for value in joined], [0., 1., 2.])
        self.assertIsNone(joined[-1][1])
        self.assertIsNotNone(joined[-1][2])

    def test_nonfinite_tolerance_is_rejected(self):
        # Reject tolerances that silently turn every finite bound comparison into a tie.
        with TemporaryDirectory() as temporary:
            for tolerance in (float('nan'), float('inf'), -1.):
                with self.subTest(tolerance=tolerance), self.assertRaises(ValueError):
                    analyze((self.reference, self.native), Path(temporary)/'analysis', tolerance)

    def test_external_process_time_is_separate_and_optional(self):
        # Preserve externally measured startup costs without changing the solver's recorded times.
        with TemporaryDirectory() as temporary:
            path = Path(temporary)/'network.native20.tsv'
            writer = Trace(path)
            writer.record(event='final', status='unsat', elapsed_s=2., total_elapsed_s=3.)
            writer.close()
            self.assertIsNone(describe(read(path), 1e-8)['process_elapsed_s'])
            path.with_suffix('.process.tsv').write_text('process_seconds\t7.25\n')
            summary = describe(read(path), 1e-8)
            self.assertEqual(summary['process_elapsed_s'], 7.25)
            self.assertEqual(summary['total_elapsed_s'], 3.)
            for invalid in ('nan', 'inf', '-1'):
                path.with_suffix('.process.tsv').write_text('process_seconds\t'+invalid+'\n')
                with self.assertRaises(ValueError):
                    read(path)

    def test_reader_and_reports_use_plain_tables(self):
        # Preserve trace measurements through TSV parsing and generate independent-trajectory reports.
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            writer = Trace(root/'network.native20.tsv')
            for value in self.native.points:
                writer.record(**value.cells)
            writer.close()
            parsed = read(root/'network.native20.tsv')
            self.assertEqual(parsed.final.number('cumulative_splits'), 3)
            analyze((self.reference, parsed), root/'analysis', 1e-8)
            self.assertTrue((root/'analysis/performance.tsv').exists())
            report = (root/'analysis/comparison.md').read_text()
            self.assertIn('not matched domains', report)
            self.assertIn('Pruned', report)
            self.assertIn('Complete records', report)
            text = (root/'analysis/README.txt').read_text()
            self.assertIn('not matched branch states', text)
            self.assertIn('maximum Adam updates', text)
            self.assertTrue((root/'analysis/configuration.tsv').exists())

    def test_protocol_uses_each_runs_recorded_configuration(self):
        # Keep legacy and revised optimizer schedules distinct without guessing from native20 profile labels.
        from artifact.benchmark.iterations.configuration import configuration, protocol
        legacy = replace(self.native, metadata={'optimizer_schedule': 'update_each_iteration',
            'root_max_updates': '100', 'child_max_updates': '20', 'queue_policy': 'priority'})
        current = replace(self.native, metadata={'optimizer_schedule': 'final_evaluation_only',
            'root_max_updates': '99', 'child_max_updates': '19', 'queue_policy': 'lifo',
            'setting_alpha_cache_dtype': 'float16', 'setting_intermediate_alpha_policy': 'spatial',
            'matmul_tf32': 'False', 'cudnn_tf32': 'False',
            'setting_intermediate_alpha_feature_policy': 'unstable',
            'setting_intermediate_alpha_feature_sparsity': '0.9'})
        self.assertEqual(configuration(legacy)['child_max_updates'], '20')
        self.assertEqual(configuration(current)['child_max_updates'], '19')
        self.assertEqual(configuration(current)['slope_cache_dtype'], 'float16')
        self.assertEqual(configuration(self.native)['child_max_updates'], 'unknown')
        conflict = replace(current, metadata=current.metadata | {'intermediate_alpha_policy': 'independent'})
        self.assertEqual(configuration(conflict)['intermediate_slope_policy'], 'spatial')
        self.assertEqual(configuration(conflict)['configuration_conflicts'], 'intermediate_slope_policy')
        rendered = protocol((legacy, current), 1e-5)
        for value in ('100 / 20', '99 / 19', 'priority', 'lifo', 'float16', 'spatial', 'False / False', 'unstable', '0.9'):
            self.assertIn(value, rendered)

    def test_slope_metadata_supports_current_and_legacy_settings(self):
        # Prefer renamed native settings while reading historical alpha metadata without rewriting evidence.
        from artifact.benchmark.iterations.configuration import configuration
        run = replace(self.native, metadata={'setting_alpha_iterations': '90', 'setting_slope_iterations': '100',
            'setting_alpha_cache_dtype': 'float16', 'setting_slope_cache_dtype': 'preserve',
            'setting_intermediate_alpha_policy': 'spatial'})
        settings = configuration(run)
        self.assertEqual(settings['root_iterations'], '100')
        self.assertEqual(settings['slope_cache_dtype'], 'preserve')
        self.assertEqual(settings['intermediate_slope_policy'], 'spatial')

    def test_timeout_outcomes_preserve_raw_labels(self):
        # Treat original timeout and native unknown-timeout as equal outcomes without discarding their raw status.
        original = Point(self.reference.final.cells | {'status': 'timeout'})
        candidate = Point(self.native.final.cells | {'status': 'unknown'})
        reference = replace(self.reference, points=(*self.reference.points[:-1], original))
        native = replace(self.native, points=(*self.native.points[:-1], candidate), metadata={'reason': 'timeout'})
        left, right = describe(reference, 1e-8), describe(native, 1e-8)
        self.assertEqual((left['raw_status'], right['raw_status']), ('timeout', 'unknown'))
        self.assertEqual((left['outcome'], left['termination_reason']), ('unknown', 'timeout'))
        self.assertEqual((right['outcome'], right['termination_reason']), ('unknown', 'timeout'))
        comparison = performance(reference, native, 1e-8)
        self.assertTrue(comparison['same_outcome'])
        self.assertTrue(comparison['same_termination_reason'])
        self.assertFalse(comparison['both_completed_same_outcome'])
        stopped = describe(replace(native, metadata={'reason': 'split_limit'}), 1e-8)
        self.assertEqual(stopped['termination_reason'], 'split_limit')
        incomplete = describe(replace(native, points=native.points[:-1], metadata={}), 1e-8)
        self.assertEqual(incomplete['outcome'], 'incomplete')
        interrupted = Point(candidate.cells | {'event': 'interrupted', 'status': 'timeout'})
        unfinished = describe(replace(native, points=(interrupted,), metadata={}), 1e-8)
        self.assertEqual(unfinished['outcome'], 'incomplete')

    def test_completion_ratios_require_final_timing(self):
        # Exclude truncated timing records even when side metadata supplies a conclusive solver outcome.
        truncated = replace(self.native, points=self.native.points[:-1], metadata={'status': 'unsat'})
        comparison = performance(self.native, truncated, 1e-8)
        self.assertTrue(comparison['same_outcome'])
        self.assertFalse(comparison['both_completed_same_outcome'])
