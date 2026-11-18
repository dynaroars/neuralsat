import csv
import math
from .alignment import asof, by_iteration, row
from .summary import comparison, describe, performance
from .human import write_report
from .configuration import configuration


def write_table(path, rows):
    # Write complete tab-separated rows while leaving unavailable measurements empty.
    if not rows:
        return
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]), delimiter='\t')
        writer.writeheader()
        writer.writerows({key: '' if value is None else value for key, value in item.items()} for item in rows)


def analyze(runs, output, tolerance):
    # Save run summaries and full iteration, split-count, and elapsed-time trajectory comparisons.
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError('Comparison tolerance must be finite and nonnegative.')
    output.mkdir(parents=True, exist_ok=True)
    write_table(output/'configuration.tsv', [configuration(run) for run in runs])
    write_table(output/'runs.tsv', [describe(run, tolerance) for run in runs])
    indexed = {(run.model, run.profile): run for run in runs}
    summaries, timings = [], []
    for model in sorted({run.model for run in runs}):
        for reference_profile, native_profile in (('reference20', 'native20'), ('reference20', 'native30'), ('native20', 'native30')):
            reference = indexed.get((model, reference_profile))
            native = indexed.get((model, native_profile))
            if reference is None or native is None:
                continue
            timings.append(performance(reference, native, tolerance))
            for axis in ('iteration', 'cumulative_splits', 'total_elapsed_s'):
                pairs = by_iteration(reference, native) if axis == 'iteration' else asof(reference, native, axis)
                rows = [row(reference, native, axis, checkpoint, left, right, tolerance) for checkpoint, left, right in pairs]
                name = f'{model}.{native_profile}-vs-{reference_profile}.{axis}.tsv'
                write_table(output/name, rows)
                summary = {'model': model, 'reference_profile': reference_profile, 'native_profile': native_profile,
                           'axis': axis, 'snapshots': len(rows), 'tolerance': tolerance, **comparison(rows)}
                summaries.append(summary)
    write_table(output/'comparisons.tsv', summaries)
    write_table(output/'performance.tsv', timings)
    __notes(output/'README.txt', tolerance)
    write_report(runs, summaries, timings, output, tolerance)
    return summaries


def __notes(path, tolerance):
    # Document alignment and timing semantics so trajectory tables cannot be mistaken for matched-domain bounds.
    path.write_text(f'''These are independent search trajectories, not matched branch states.
Bound comparisons use finite queue_lower only while both queues remain nonempty.
The reference empty-queue displayed sentinel and conservative closed margin are never compared.
Multiple-root-group traces retain timing/work summaries but skip queue-bound comparisons.
Tolerance for stronger/weaker/tied classification: {tolerance:.12g}.

Iteration tables fully join every observed loop counter from either run, with an empty counterpart when absent.
Equal iteration counters do not mean identical work or branches.
Cumulative-split and total-elapsed joins use the latest observation at or before each checkpoint.
Both original axis values and alignment gaps are retained; no interpolation is performed.
As-of work/time axes stop at the smaller last observed axis of the two runs.
Outer iteration joins retain actual later observations but never invent a terminated counterpart.
Before one run has an observation, its snapshot is missing rather than inferred.
Counts describe sampled observations and are not weighted durations or paired-layer regressions.

Per-run configuration is read from raw metadata and written to configuration.tsv.
Missing metadata fields remain unknown; profile names do not imply optimizer schedules or queue policies.
Configured root/child iterations and maximum Adam updates are reported separately.
Final-evaluation-only schedules permit one fewer update than configured evaluations; early stopping can reduce both.
Matmul/cuDNN TF32, cached-slope precision, intermediate-slope sharing, spatial coefficient representation,
probe interval policy, checkpointing, batch, seed, and thread settings are retained when recorded.
Differences in these settings must be considered before interpreting time or bound comparisons.
Original binary64-to-float32 parsing and native exact literals with outward-enclosed working bounds
are not claimed to produce bit-identical input boxes.
Raw solver status/reason and normalized outcome/termination reason are retained separately.
Reference timeout and native unknown with timeout reason both normalize to unknown/timeout.
Incomplete traces remain explicitly incomplete instead of becoming solver outcomes.

Root elapsed includes preprocessing/compilation until the first root queue is ready.
Setup elapsed is total_elapsed_s minus solver_elapsed_s.
BaB elapsed is solver_elapsed_s minus first-root elapsed, including interrupted work and trace overhead.
Throughput counts committed parent splits per BaB elapsed second, not picked roots or generated children.
Iteration mean/median/p95 use completed iteration events; p95 is the nearest-rank percentile.
Interrupted tail events are counted separately.
Performance ratios are observed ratios, not speedup claims when either run times out or statuses differ.
Final cover_lower is reported for context only and is not used in cross-solver bound comparisons.
''')
