from time import monotonic
from beartype import beartype


@beartype
class Budget:
    # Share a monotonic deadline across successive solver stages.
    def __init__(self, timeout: int | float | None):
        # Set a monotonic deadline or leave the computation without a time limit.
        self.started = monotonic()
        self.deadline = float('inf') if timeout is None else self.started + timeout

    @property
    def elapsed(self) -> float:
        # Measure elapsed wall-clock time from the budget's monotonic start time.
        return monotonic() - self.started

    @property
    def expired(self) -> bool:
        # Check whether the shared monotonic deadline has been reached.
        return monotonic() >= self.deadline
