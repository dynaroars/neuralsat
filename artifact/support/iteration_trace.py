import csv
from pathlib import Path
from time import monotonic


class Trace:
    # Write comparable per-step telemetry and separate run metadata as plain tab-separated text.
    fields = ('event', 'iteration', 'original_iteration', 'picked', 'splits', 'generated_children',
              'pruned_children', 'cumulative_picked', 'cumulative_splits', 'cumulative_children',
              'pending', 'queue_lower', 'closed_lower', 'cover_lower', 'displayed_lower',
              'original_visited', 'root_elapsed_s', 'iteration_s', 'elapsed_s', 'total_elapsed_s', 'status')

    def __init__(self, path: Path):
        # Create the trace and metadata streams without mixing explanatory text into metric rows.
        path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = path.open('w', newline='')
        self.meta_stream = path.with_suffix('.meta.tsv').open('w', newline='')
        self.writer = csv.DictWriter(self.stream, fieldnames=self.fields, delimiter='\t')
        self.meta_writer = csv.writer(self.meta_stream, delimiter='\t')
        self.writer.writeheader()
        self.meta_writer.writerow(('key', 'value'))
        self.overhead = 0.

    def record(self, **values):
        # Preserve missing fields as empty cells and retain floating-point values without decimal truncation.
        started = monotonic()
        self.writer.writerow(values)
        self.stream.flush()
        self.overhead += monotonic()-started

    def metadata(self, **values):
        # Append explicitly named settings and final measurements to the metadata table.
        self.meta_writer.writerows(values.items())
        self.meta_stream.flush()

    def close(self):
        # Flush trace streams and record the time spent writing metric rows.
        self.metadata(trace_write_seconds=self.overhead)
        self.stream.close()
        self.meta_stream.close()
