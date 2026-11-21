from beartype import beartype
from ...common.registry import Registry


schedulers = Registry('domain scheduling')


@beartype
class Priority:
    # Select domains using the task's bound priority independently of storage positions.
    def select(self, storage, candidates, count, task):
        # Return the requested highest-priority eligible domain indices.
        priority = task.priority(storage.values(('bound',))[candidates])
        return candidates[priority.topk(count).indices]


@beartype
class LIFO:
    # Select the newest eligible domains while preserving their insertion order within the batch.
    def select(self, storage, candidates, count, task):
        # Recover stack order even after physical storage compaction moves surviving entries.
        newest = storage.order[candidates].topk(count).indices.flip(0)
        return candidates[newest]


@beartype
class FIFO:
    # Select the oldest eligible domains independently of their physical storage positions.
    def select(self, storage, candidates, count, task):
        # Preserve insertion order after compaction moves surviving domains into vacant rows.
        oldest = storage.order[candidates].topk(count, largest=False).indices
        return candidates[oldest]


@beartype
class Shallow:
    # Explore shallow near-verified domains first to obtain diverse short conflict clauses.
    def select(self, storage, candidates, count, task):
        # Sort by depth and then by the inverse of ordinary worst-domain priority.
        priority = task.priority(storage.values(('bound',))[candidates])
        order = priority.argsort(stable=True)
        depths = storage.values(('depth',))[candidates][order]
        order = order[depths.argsort(stable=True)]
        return candidates[order[:count]]


schedulers.register('priority')(Priority())
schedulers.register('lifo')(LIFO())
schedulers.register('shallow')(Shallow())

schedulers.register('fifo')(FIFO())
