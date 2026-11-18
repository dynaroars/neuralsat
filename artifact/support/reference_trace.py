from math import inf
from time import perf_counter, time
from artifact.support.iteration_trace import Trace
import torch


class ReferenceTrace:
    # Record complete original-verifier iterations without changing its numerical decisions.
    def __init__(self, path, main_start, budget):
        # Open a tab-separated trace with explicit queue, covering-bound, and work counters.
        self.writer = Trace(path)
        self.main_start = main_start
        self.writer.metadata(effective_solver_budget_s=budget, dtype='float32',
                             root_iterations=100, child_iterations=20, queue_policy='LIFO',
                             attack=False, restart=False, stabilize=False, optional_mip=False, leaf_lp=True,
                             deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                             bounds_scope='current_objective_group', device=torch.cuda.get_device_name(),
                             torch_version=torch.__version__, cuda_version=torch.version.cuda,
                             actual_threads=torch.get_num_threads(),
                             matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
                             cudnn_tf32=torch.backends.cudnn.allow_tf32)
        self.started = self.clock()
        self.iteration = self.picked = self.splits = self.children = self.pruned = 0
        self.total_splits = self.total_children = self.total_picked = 0
        self.closed = inf
        self.root_elapsed = 0.
        self.root_recorded = False
        self.queue = []

    def clock(self):
        # Synchronize pending CUDA work before measuring a verifier phase boundary.
        torch.cuda.synchronize()
        return perf_counter()

    def begin(self):
        # Reset per-iteration work counters while preserving cumulative counts.
        self.iteration += 1
        self.picked = self.splits = self.children = self.pruned = 0
        return self.clock()

    def close_margins(self, lower, rhs):
        # Retain a valid lower margin for every region excluded by affine bounds.
        margin = (lower.detach()-rhs.to(lower)).flatten(1).amax(1)
        positive = margin[margin > 0]
        if positive.numel():
            self.closed = min(self.closed, float(positive.min()))
        return positive.numel()

    def emit(self, verifier, event, duration, status=''):
        # Write one immutable event using pending bounds and separate original display counters.
        self.root_recorded |= event == 'root'
        queue = self.queue
        pending = len(queue)
        lower = float((queue.all_output_lowers-queue.all_rhs).amax(1).amin()) if pending else inf
        displayed = lower if pending else 1e-6
        self.writer.record(event=event, iteration=self.iteration, original_iteration=verifier.iteration,
            picked=self.picked, splits=self.splits, generated_children=self.children,
            cumulative_splits=self.total_splits, cumulative_children=self.total_children,
            pruned_children=self.pruned, cumulative_picked=self.total_picked,
            pending=pending, queue_lower=lower, closed_lower=self.closed, cover_lower=min(lower, self.closed),
            displayed_lower=displayed, original_visited=getattr(queue, 'visited', 0),
            root_elapsed_s=self.root_elapsed, iteration_s=duration, elapsed_s=self.clock()-self.started, total_elapsed_s=time()-self.main_start, status=status)

    def finish(self, verifier, status):
        # Emit the terminal outcome even when preprocessing bypassed the ordinary BaB loop.
        if not self.root_recorded:
            self.root_elapsed = self.clock()-self.started
            self.emit(verifier, 'root', 0., str(status))
        if str(status) in ('sat', 'invalid_cex', 'error'):
            self.closed = -inf
        self.picked = self.splits = self.children = self.pruned = 0
        self.emit(verifier, 'final', 0., str(status))
        self.writer.metadata(status=str(status), total_elapsed_s=time()-self.main_start,
                             setup_s=time()-self.main_start-(self.clock()-self.started))
        self.writer.close()
