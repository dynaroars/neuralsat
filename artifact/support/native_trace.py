from contextlib import ExitStack
from time import monotonic
from unittest.mock import patch
import torch
from neuralsat.search.domains.storage import DomainStorage
from neuralsat.search.policies.fsb import FSB
from neuralsat.solver.tasks.verification import VerificationTask
from .observed_method import ObservedMethod


class NativeTrace:
    # Observe real solver iterations without replacing search, branching, bounding, or queue selection.
    def __init__(self, writer, total_started):
        # Track separate selection, committed split, construction, and wall-clock totals.
        self.writer, self.total_started = writer, total_started
        self.started = self.phase_started = monotonic()
        self.iteration = self.cumulative_picked = self.cumulative_splits = self.cumulative_children = 0
        self.picked = self.splits = self.generated = self.pruned = 0
        self.task = self.storage = None
        self.last = {}
        self.stack = ExitStack()

    def __enter__(self):
        # Wrap only externally visible queue and task events in the existing production engine.
        targets = ((DomainStorage, 'select', self.select), (DomainStorage, 'replace', self.replace),
                   (FSB, 'split', self.split), (VerificationTask, 'stop', self.stop),
                   (VerificationTask, 'result', self.result))
        for owner, name, callback in targets:
            self.stack.enter_context(patch.object(owner, name, ObservedMethod(getattr(owner, name), callback)))
        return self

    def __exit__(self, *exception):
        # Restore every original production method even when a benchmark fails.
        self.stack.__exit__(*exception)

    def select(self, original, storage, indices):
        # Count parents selected for actual search independently of candidate-probe copies.
        result = original(storage, indices)
        self.picked += indices.numel()
        self.cumulative_picked += indices.numel()
        return result

    def split(self, original, policy, batch, task):
        # Count chosen child construction while excluding all internal FSB trial partitions.
        result = original(policy, batch, task)
        self.generated += len(result.children)
        self.cumulative_children += len(result.children)
        return result

    def replace(self, original, storage, indices, children):
        # Count a parent split only when its bounded children replace the retained parent cover.
        result = original(storage, indices, children)
        self.splits += indices.numel()
        self.cumulative_splits += indices.numel()
        self.pruned += self.generated-len(children)
        return result

    def stop(self, original, task, storage):
        # Record the optimized root and every completed batch after production stopping logic runs.
        result = original(task, storage)
        torch.cuda.synchronize()
        now = monotonic()
        root = task is not self.task
        self.task, self.storage = task, storage
        if root:
            self.writer.metadata(original_cases=len(task.problem.cases))
        else:
            self.iteration += 1
        self.__record('root' if root else 'iteration', now, now-self.phase_started, result or '')
        self.picked = self.splits = self.generated = self.pruned = 0
        self.phase_started = monotonic()
        return result

    def result(self, original, task, storage, reason, splits):
        # Preserve aborted-probe work separately when timeout prevents a selected partition from committing.
        result = original(task, storage, reason, splits)
        torch.cuda.synchronize()
        if self.picked or self.generated:
            self.iteration += 1
            self.task, self.storage = task, storage
            self.__record('interrupted', monotonic(), monotonic()-self.phase_started, reason)
            self.picked = self.splits = self.generated = self.pruned = 0
        return result

    def finish(self, status, reason, lower):
        # Record the public final status and bound without counting another search iteration.
        torch.cuda.synchronize()
        now = monotonic()
        row = dict(self.last)
        row.update(event='final', iteration=self.iteration, picked=0, splits=0, generated_children=0,
                   pruned_children=0, iteration_s=0., elapsed_s=now-self.started,
                   total_elapsed_s=now-self.total_started, status=status)
        self.writer.record(**row)
        self.writer.metadata(status=status, reason=reason, public_lower=lower, solver_seconds=now-self.started,
                             total_seconds=now-self.total_started, cumulative_splits=self.cumulative_splits,
                             cumulative_picked=self.cumulative_picked, cumulative_children=self.cumulative_children)

    def __record(self, event, now, duration, status):
        # Measure the open queue separately from the task's archive of already closed regions.
        pending = len(self.storage)
        values = self.storage.values(('bound',))
        queue = float(values.reshape(pending, -1).amax(1).amin()) if pending else float('inf')
        closed = float(self.task.closed)
        self.last = dict(event=event, iteration=self.iteration, picked=self.picked, splits=self.splits,
                         generated_children=self.generated, pruned_children=self.pruned,
                         cumulative_picked=self.cumulative_picked, cumulative_splits=self.cumulative_splits,
                         cumulative_children=self.cumulative_children, pending=pending, queue_lower=queue,
                         closed_lower=closed, cover_lower=min(queue, closed),
                         root_elapsed_s=duration if event == 'root' else '', iteration_s=0. if event == 'root' else duration,
                         elapsed_s=now-self.started, total_elapsed_s=now-self.total_started, status=status)
        self.writer.record(**self.last)
