import argparse
import csv
from pathlib import Path


def summarize(folder):
    # Summarize complete or partial actual-trajectory decision and candidate comparisons from their raw TSV files.
    columns = ('model', 'iterations', 'parents', 'different_decisions', 'max_primary_score_error',
               'max_backup_score_error', 'shared_candidates', 'reference_only', 'native_only', 'max_child_prediction_error', 'max_fixed_crown_error')
    results = []
    for path in sorted(folder.glob('*.decisions.tsv')):
        with path.open() as stream:
            decisions = list(csv.DictReader(stream, delimiter='\t'))
        with path.with_name(path.stem+'.probes.tsv').open() as stream:
            probes = list(csv.DictReader(stream, delimiter='\t'))
        shared = [row for row in probes if row['candidate_source'] == 'both']
        delta = max((abs(float(row['native_'+side])-float(row['reference_'+side]))
                     for row in shared for side in ('positive', 'negative')), default=0.)
        fixed = max((abs(float(row['fixed_crown_'+side])-float(row['reference_'+side]))
                     for row in shared if 'fixed_crown_positive' in row for side in ('positive', 'negative')), default=None)
        values = (path.name.removesuffix('.decisions.tsv'), len({row['iteration'] for row in decisions}), len(decisions),
                  sum(row['same_decision'] == 'False' for row in decisions),
                  max((float(row['primary_score_max_error']) for row in decisions), default=0.),
                  max((float(row['backup_score_max_error']) for row in decisions), default=0.), len(shared),
                  sum(row['candidate_source'] == 'reference_only' for row in probes),
                  sum(row['candidate_source'] == 'native_only' for row in probes), delta, fixed)
        results.append(values)
    with (folder/'summary.tsv').open('w', newline='') as stream:
        writer = csv.writer(stream, delimiter='\t')
        writer.writerow(columns)
        writer.writerows(results)
    for values in results:
        print(' '.join(f'{key}={value}' for key, value in zip(columns, values, strict=True)))


def main():
    # Build a reproducible TSV summary without loading models or running GPU computation.
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    summarize(parser.parse_args().folder)


if __name__ == '__main__':
    main()
