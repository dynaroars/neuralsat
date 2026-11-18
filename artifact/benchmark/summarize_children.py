import argparse
import csv
from math import isfinite
from pathlib import Path


def summarize(path, tolerance):
    # Aggregate matched original-child comparisons without treating closed margins as optimization objectives.
    if not isfinite(tolerance) or tolerance < 0:
        raise ValueError('Comparison tolerance must be finite and nonnegative.')
    groups = {}
    with Path(path).open() as stream:
        for row in csv.DictReader(stream, delimiter='\t'):
            iteration = int(row['iteration'])
            group = groups.setdefault(iteration, {'iteration': iteration, 'children': 0, 'reference_unresolved': 0,
                'weaker_unresolved': 0, 'lost_reference_closures': 0, 'minimum_unresolved_difference': None,
                'maximum_unresolved_difference': None})
            native, reference = float(row['native_margin']), float(row['reference_margin'])
            if not isfinite(native) or not isfinite(reference):
                raise ValueError('Matched child comparisons require finite native and reference margins.')
            group['children'] += 1
            if reference <= 0:
                difference = native-reference
                group['reference_unresolved'] += 1
                group['weaker_unresolved'] += difference < -tolerance
                previous = group['minimum_unresolved_difference']
                group['minimum_unresolved_difference'] = difference if previous is None else min(previous, difference)
                previous = group['maximum_unresolved_difference']
                group['maximum_unresolved_difference'] = difference if previous is None else max(previous, difference)
            else:
                group['lost_reference_closures'] += native <= 0
    return [groups[iteration] for iteration in sorted(groups)]


def main():
    # Write one plain TSV row per observed iteration for the same reference-chosen children.
    parser = argparse.ArgumentParser()
    parser.add_argument('input', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--tolerance', type=float, default=1e-5)
    args = parser.parse_args()
    rows = summarize(args.input, args.tolerance)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', newline='') as stream:
        if rows:
            writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]), delimiter='\t')
            writer.writeheader()
            writer.writerows(rows)


if __name__ == '__main__':
    main()
