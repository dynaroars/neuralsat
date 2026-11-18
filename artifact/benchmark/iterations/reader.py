import csv
from dataclasses import dataclass
from functools import cached_property
from math import isfinite, isnan
from pathlib import Path
from artifact.support.iteration_trace import Trace


@dataclass(frozen=True)
class Point:
    # Retain one observed trace event without inventing measurements for missing cells.
    cells: dict[str, str]

    def number(self, name):
        # Parse an available numeric field and preserve unavailable or NaN entries as missing.
        text = self.cells.get(name, '')
        if not text:
            return None
        value = float(text)
        return None if isnan(value) else value

    @property
    def event(self):
        # Return the event category supplied by the observational harness.
        return self.cells['event']


@dataclass(frozen=True)
class Run:
    # Associate one solver profile with its observations and separately recorded configuration.
    model: str
    profile: str
    path: Path
    points: tuple[Point, ...]
    metadata: dict[str, str]

    @cached_property
    def roots(self):
        # Select completed root constructions without counting them as BaB iterations.
        return tuple(point for point in self.points if point.event == 'root')

    @cached_property
    def iterations(self):
        # Select completed loop calls while excluding the separate interrupted tail event.
        return tuple(point for point in self.points if point.event == 'iteration')

    @cached_property
    def final(self):
        # Return the explicit terminal event or the last observation from an incomplete trace.
        return next((point for point in reversed(self.points) if point.event == 'final'), self.points[-1])


def read(path):
    # Read one standard trace and validate cumulative counters and timing before alignment.
    with path.open(newline='') as stream:
        reader = csv.DictReader(stream, delimiter='\t')
        if reader.fieldnames != list(Trace.fields):
            raise ValueError(f'Unexpected trace schema: {path}')
        points = tuple(Point(row) for row in reader)
    if not points:
        raise ValueError(f'Empty trace: {path}')
    for field in ('iteration', 'cumulative_picked', 'cumulative_splits', 'cumulative_children', 'elapsed_s', 'total_elapsed_s'):
        previous = -float('inf')
        for point in points:
            value = point.number(field)
            if value is not None:
                if value < previous:
                    raise ValueError(f'Nonmonotone {field} in {path}')
                previous = value
    metadata = {}
    meta_path = path.with_suffix('.meta.tsv')
    if meta_path.exists():
        with meta_path.open(newline='') as stream:
            metadata = {row['key']: row['value'] for row in csv.DictReader(stream, delimiter='\t')}
    process_path = path.with_suffix('.process.tsv')
    if process_path.exists():
        with process_path.open(newline='') as stream:
            measurements = dict(csv.reader(stream, delimiter='\t'))
        seconds = float(measurements['process_seconds'])
        if not isfinite(seconds) or seconds < 0:
            raise ValueError(f'Invalid whole-process duration: {process_path}')
        metadata['process_seconds'] = str(seconds)
    model, profile = path.stem.rsplit('.', 1)
    return Run(model, profile, path, points, metadata)


def discover(directory):
    # Find profile traces while excluding their metadata and generated analysis tables.
    paths = sorted(path for path in directory.glob('*.tsv') if not path.name.endswith('.meta.tsv'))
    return tuple(read(path) for path in paths if path.stem.rsplit('.', 1)[-1] in ('reference20', 'native20', 'native30'))
