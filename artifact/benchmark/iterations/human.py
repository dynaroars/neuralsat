from .formatting import count, link, margin, number, outcome, table
from .summary import describe
from .configuration import protocol


def write_report(runs, comparisons, timings, output, tolerance):
    # Generate a repeatable human-readable report from the same measurements as the complete TSV tables.
    rows = [describe(run, tolerance) for run in runs]
    finished = sum(row['trace_complete'] for row in rows)
    models = sorted({run.model for run in runs})
    text = '# Standard BaB iteration comparison\n\n'
    text += f'{finished} of {len(rows)} currently present profile traces have final events, across {len(models)} models. '
    text += 'Absent profiles are not assumed to have run; incomplete rows show observed progress rather than final runtime.\n\n'
    text += ('These are independent search trajectories, **not matched domains or branch decisions**. '
             'Raw per-iteration records are preserved; time and work comparisons never extrapolate beyond either run.\n\n')
    text += protocol(runs, tolerance)
    text += '## Results and timing\n\nAll times are seconds; total includes model/specification loading. '
    text += 'Root includes compilation/preprocessing and both root bounding phases. Iteration p95 uses nearest rank.\n\n'
    text += 'Process, when recorded externally, also includes interpreter startup, imports, CUDA initialization, and shutdown. Missing process measurements are not estimated.\n\n'
    text += table(('Model', 'Profile', 'Outcome', 'Process', 'Total', 'Root', 'Mean iteration', 'p95 iteration'),
                  ((row['model'], row['profile'], outcome(row), number(row['process_elapsed_s']), number(row['total_elapsed_s']), number(row['root_elapsed_s']),
                    number(row['iteration_mean_s']), number(row['iteration_p95_s'])) for row in rows))
    text += '## Work and queue size\n\nSplits count committed parent replacements; generated children exclude temporary FSB probes. '
    text += 'Interrupted chosen-child construction can increase generated children without committing a split. Pruned counts exclude root closures.\n\n'
    text += table(('Model', 'Profile', 'Iterations', 'Splits', 'Generated', 'Pruned', 'Max pending', 'Final pending', 'Splits/BaB second'),
                  ((row['model'], row['profile'], count(row['iterations']), count(row['cumulative_splits']),
                    count(row['cumulative_children']), count(row['pruned_children']), count(row['maximum_pending']),
                    count(row['final_pending']), number(row['splits_per_bab_second'], 1)) for row in rows))
    text += '## Root and final lower bounds\n\nPending bounds are the worst margin in the open queue. An empty queue has no pending lower bound. '
    text += 'Final covering bounds include closed regions; the reference may conservatively use zero for LP/preprocessing closures, so covering margins are not ranked across solvers.\n\n'
    text += table(('Model', 'Profile', 'Root pending LB', 'Final pending LB', 'Final covering LB', 'Observed queue-bound drops'),
                  ((row['model'], row['profile'], margin(row['step_0_queue_lower']), margin(row['final_queue_lower']),
                    margin(row['final_cover_lower']), count(row['queue_bound_drop_count'])) for row in rows))
    text += __timing_ratios(timings)
    text += __progress(comparisons)
    text += __details(runs, timings, output)
    (output/'comparison.md').write_text(text)


def __timing_ratios(rows):
    # Restrict completion-time ratios to pairs that both finish with the same conclusive result.
    text = '## Completed-result timing ratios\n\nRatios are second profile / first profile; above one means more elapsed time. '
    text += 'Only pairs with the same conclusive SAT/UNSAT result appear here. Timed-out observed durations are available in the timing table, not interpreted as speedups.\n\n'
    selected = [row for row in rows if row['both_completed_same_outcome']]
    return text+table(('Model', 'Second / first', 'Process ratio', 'Total ratio', 'Root ratio', 'BaB ratio', 'Mean-iteration ratio', 'p95-iteration ratio'),
                      ((row['model'], row['native_profile']+' / '+row['reference_profile'],
                        number(row['native_to_reference_process_elapsed_s']), number(row['native_to_reference_total_elapsed_s']), number(row['native_to_reference_root_elapsed_s']),
                        number(row['native_to_reference_bab_elapsed_s']), number(row['native_to_reference_iteration_mean_s']),
                        number(row['native_to_reference_iteration_p95_s'])) for row in selected))


def __progress(rows):
    # Present stronger/weaker snapshot counts with missing and completed-queue observations kept separate.
    text = '## Aligned queue-progress comparisons\n\nDelta is second profile minus first profile; positive is a stronger pending lower bound. '
    text += 'W/S/T means weaker/stronger/tied finite snapshots. Missing counterparts and empty queues are excluded from those counts. '
    text += 'Multiple-root-group traces omit queue-bound comparisons because their active groups need not cover the same original input space.\n\n'
    names = {'iteration': 'iteration', 'cumulative_splits': 'committed splits', 'total_elapsed_s': 'total time'}
    return text+table(('Model', 'Second / first', 'Axis', 'W / S / T', 'Minimum delta', 'Missing first / second', 'Empty queue'),
                      ((row['model'], row['native_profile']+' / '+row['reference_profile'], names[row['axis']],
                        f"{row['native_weaker']} / {row['native_stronger']} / {row['tied']}", margin(row['minimum_queue_delta']),
                        f"{row['missing_reference_snapshots']} / {row['missing_native_snapshots']}", row['empty_queue']) for row in rows))


def __details(runs, timings, output):
    # Link the readable report to every complete aligned table and original observed trace.
    text = '## Complete records\n\n'
    text += ' · '.join(link(name, output/name) for name in ('runs.tsv', 'configuration.tsv', 'performance.tsv', 'comparisons.tsv', 'README.txt'))+'\n\n'
    entries = []
    for row in timings:
        base = f"{row['model']}.{row['native_profile']}-vs-{row['reference_profile']}"
        entries.append((row['model'], row['native_profile']+' / '+row['reference_profile'],
                        link('every iteration', output/(base+'.iteration.tsv')),
                        link('work checkpoints', output/(base+'.cumulative_splits.tsv')),
                        link('time checkpoints', output/(base+'.total_elapsed_s.tsv'))))
    text += table(('Model', 'Second / first', 'Iterations', 'Work', 'Time'), entries)
    provenance = output.parent/'reference-reuse.txt'
    if provenance.exists():
        text += link('Reused reference baseline provenance', provenance)+'.\n\n'
    text += 'Raw traces: '+', '.join(link(run.model+'.'+run.profile, run.path) for run in runs)+'.\n'
    return text
