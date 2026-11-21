from dataclasses import dataclass
from beartype import beartype


@beartype
@dataclass
class Frontier:
    # Return a complete pending cover and its cumulative search cost from the shared engine.
    storage: object
    reason: str
    splits: int
    finished: bool


@beartype
class ExploratoryTask:
    # Delegate bounds and learned clauses while limiting exploration to a configured number of rounds.
    def __init__(self, task, root, settings):
        # Keep the original solver task and an independently covered exploratory frontier.
        self.task, self.root, self.settings = task, root, settings
        self.rounds, self.finished = 0, False

    def __getattr__(self, name):
        # Share the original abstraction and stopping state without duplicating application behavior.
        return getattr(self.task, name)

    def stop(self, storage):
        # Honor ordinary solver completion before stopping at the exploratory round limit.
        reason = self.task.stop(storage)
        if reason is not None:
            self.finished = True
            return reason
        if self.rounds >= self.settings.exploration_rounds:
            return 'exploration_limit'
        self.rounds += 1
        return None

    def result(self, storage, reason, splits):
        # Preserve the entire unresolved cover for restoration or continued ordinary search.
        return Frontier(storage, reason, splits, self.finished)
