import argparse
import math
from pathlib import Path
from artifact.benchmark.iterations.reader import discover
from artifact.benchmark.iterations.report import analyze


def main():
    # Analyze isolated standard-BaB profile traces without running either solver or touching GPU state.
    from neuralsat.settings import DEFAULTS
    parser = argparse.ArgumentParser()
    parser.add_argument('results', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--tolerance', type=float, default=DEFAULTS.test_tolerance)
    args = parser.parse_args()
    if not math.isfinite(args.tolerance) or args.tolerance < 0:
        parser.error('--tolerance must be finite and nonnegative.')
    runs = discover(args.results)
    if not runs:
        parser.error('No MODEL.reference20/native20/native30.tsv traces found.')
    output = args.output or args.results/'analysis'
    summaries = analyze(runs, output, args.tolerance)
    print(f'Analyzed {len(runs)} traces; wrote {len(summaries)} trajectory comparisons to {output}.')
    print('Comparisons describe independent search progress, not matching branches or layer bounds.')


if __name__ == '__main__':
    main()
