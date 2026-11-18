from math import ceil, isfinite
from statistics import mean, median
from .outcome import normalized
from .configuration import configuration


def describe(run, tolerance):
    # Summarize observed solver work and elapsed time without mixing root cases with split parents.
    final = run.final
    durations = [point.number('iteration_s') for point in run.iterations if point.number('iteration_s') is not None]
    roots = run.roots
    root_time = roots[0].number('root_elapsed_s') if roots else None
    if not roots and not run.iterations:
        root_time = final.number('elapsed_s')
    elapsed, total = final.number('elapsed_s'), final.number('total_elapsed_s')
    bab = None if elapsed is None or root_time is None else max(0., elapsed-root_time)
    splits = final.number('cumulative_splits')
    pending = [point.number('pending') for point in run.points if point.number('pending') is not None]
    first = roots[0] if roots else final
    result = {'model': run.model, 'profile': run.profile, **normalized(run),
              'trace_complete': final.event == 'final', 'root_groups': len(roots), 'iterations': len(run.iterations),
              'interrupted_events': sum(point.event == 'interrupted' for point in run.points),
              'root_elapsed_s': root_time, 'solver_elapsed_s': elapsed, 'total_elapsed_s': total,
              'process_elapsed_s': float(run.metadata['process_seconds']) if 'process_seconds' in run.metadata else None,
              'setup_elapsed_s': None if total is None or elapsed is None else total-elapsed,
              'bab_elapsed_s': bab, 'cumulative_picked': final.number('cumulative_picked'),
              'cumulative_splits': splits, 'cumulative_children': final.number('cumulative_children'),
              'pruned_children': sum(point.number('pruned_children') or 0 for point in run.points
                                     if point.event in ('iteration', 'interrupted')) if run.roots or run.iterations else None,
              'splits_per_bab_second': splits/bab if splits is not None and bab else None,
              'iteration_mean_s': mean(durations) if durations else None,
              'iteration_median_s': median(durations) if durations else None,
              'iteration_p95_s': sorted(durations)[ceil(.95*len(durations))-1] if durations else None,
              'maximum_pending': max(pending) if pending else None,
              'step_0_queue_lower': first.number('queue_lower') if first.number('pending') else None,
              'final_pending': final.number('pending'), 'final_queue_lower': final.number('queue_lower') if final.number('pending') else None,
              'final_cover_lower': final.number('cover_lower'), 'queue_bound_drop_count': drops(run, tolerance)}
    result.update(configuration(run))
    for name in ('trace_write_seconds',):
        result[name] = run.metadata.get(name, run.metadata.get('cpu_threads', '') if name == 'threads' else '')
    return result


def drops(run, tolerance):
    # Count observed queue-margin decreases within a root group rather than across distinct root problems.
    previous, count = None, 0
    for point in run.points:
        if point.event == 'root':
            previous = None
        value = point.number('queue_lower')
        if point.number('pending') and value is not None and isfinite(value):
            count += int(previous is not None and value < previous-tolerance)
            previous = value
    return count


def comparison(rows):
    # Count trajectory snapshots by margin relation without claiming paired branching or equal optimization effort.
    names = ('native_weaker', 'native_stronger', 'tied', 'empty_queue', 'missing_snapshot', 'multiple_root_groups',
             'missing_pending_count', 'missing_finite_bound')
    result = {name: sum(row['comparison'] == name for row in rows) for name in names}
    result['missing_reference_snapshots'] = sum(not row['reference_event'] for row in rows)
    result['missing_native_snapshots'] = sum(not row['native_event'] for row in rows)
    deltas = [row['queue_lower_delta'] for row in rows if row['queue_lower_delta'] is not None]
    result['minimum_queue_delta'] = min(deltas) if deltas else None
    result['maximum_queue_delta'] = max(deltas) if deltas else None
    return result


def performance(reference, native, tolerance):
    # Report observed timing ratios separately from status equality and trajectory-bound comparisons.
    left, right = describe(reference, tolerance), describe(native, tolerance)
    result = {'model': reference.model, 'reference_profile': reference.profile, 'native_profile': native.profile,
              'reference_raw_status': left['raw_status'], 'native_raw_status': right['raw_status'],
              'reference_outcome': left['outcome'], 'native_outcome': right['outcome'],
              'reference_termination_reason': left['termination_reason'], 'native_termination_reason': right['termination_reason'],
              'same_outcome': left['outcome'] == right['outcome'],
              'same_termination_reason': left['termination_reason'] == right['termination_reason'],
              'both_completed_same_outcome': left['trace_complete'] and right['trace_complete']
              and left['outcome'] == right['outcome'] and left['outcome'] in ('sat', 'unsat')}
    for metric in ('root_elapsed_s', 'total_elapsed_s', 'process_elapsed_s', 'bab_elapsed_s', 'iteration_mean_s',
                   'iteration_median_s', 'iteration_p95_s', 'splits_per_bab_second', 'maximum_pending'):
        a, b = left[metric], right[metric]
        result['reference_'+metric], result['native_'+metric] = a, b
        result['native_to_reference_'+metric] = b/a if a is not None and b is not None and a > 0 else None
    return result
