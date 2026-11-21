from beartype import beartype
import torch
from .task import Frontier


@beartype
class DiverseTask:
    # Bound alternative work items while keeping completion and closed-region accounting local.
    def __init__(self, task, root, archive, settings):
        # Share globally valid clauses and witnesses while retaining an independent work budget.
        self.task, self.root, self.archive, self.settings = task, root, archive, settings
        self.rounds = 0

    def __getattr__(self, name):
        # Delegate common branching operations to the original solver task.
        return getattr(self.task, name)

    def evaluate(self, batch):
        # Capture auxiliary closed regions without changing the original covering bound.
        saved = self.task.closed
        self.task.closed = self.task.empty_closed()
        try:
            self.task.evaluate(batch)
            self.archive.record(batch, self.task.closed, evaluated=True)
        finally:
            self.task.closed = saved

    def prune(self, batch):
        # Record actual certificates before removing resolved work items from the heuristic frontier.
        saved = self.task.closed
        self.task.closed = self.task.empty_closed()
        try:
            result = self.task.prune(batch)
            self.archive.record(batch, self.task.closed, survivors=result)
            return result
        finally:
            self.task.closed = saved

    def stop(self, storage):
        # Keep only promising work items without treating the discarded alternatives as proven regions.
        if getattr(self.task, 'assignment', None) is not None:
            return 'witness'
        if not len(storage):
            return 'exploration_empty'
        if len(storage) > self.settings.exploration_batch_size:
            priority = self.task.priority(storage.values(('bound',)))
            order = priority.argsort(stable=True)
            discarded = order[self.settings.exploration_batch_size:]
            empty = storage.select(torch.empty(0, dtype=torch.long))
            storage.replace(discarded, empty)
        if self.rounds >= self.settings.exploration_rounds:
            return 'exploration_limit'
        self.rounds += 1
        return None

    def result(self, storage, reason, splits):
        # Return only exploration progress because this work frontier is not a covering partition.
        return Frontier(storage, reason, splits, False)
