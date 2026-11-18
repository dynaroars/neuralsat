from pathlib import Path
import torch


class OperatorProfile:
    # Record CPU and CUDA operator costs as text tables without exporting an event trace.
    def __init__(self, output: Path):
        # Retain input shapes to distinguish small repeated kernels from large tensor operations.
        self.output = output
        self.profile = torch.profiler.profile(activities=(torch.profiler.ProfilerActivity.CPU,
                                                        torch.profiler.ProfilerActivity.CUDA),
                                              record_shapes=True)

    def __enter__(self):
        # Start operator collection for the existing synchronized root computation.
        self.profile.__enter__()
        return self

    def __exit__(self, *error):
        # Write aggregate CPU and CUDA costs after profiling without serializing the underlying events.
        result = self.profile.__exit__(*error)
        self.output.parent.mkdir(parents=True, exist_ok=True)
        with self.output.open('w') as stream:
            stream.write('Instrumented root diagnostic; timings include profiler overhead and are not benchmark results.\n')
            stream.write('Self CPU time includes launch/dispatch work; CUDA time sums kernel duration and is not wall time.\n\n')
            for shapes in (False, True):
                averages = self.profile.key_averages(group_by_input_shape=shapes)
                for order in ('self_cpu_time_total', 'self_device_time_total'):
                    stream.write(f'Group by shapes: {shapes}; sorted by {order}\n')
                    stream.write(averages.table(sort_by=order, row_limit=60)+'\n\n')
        return result
