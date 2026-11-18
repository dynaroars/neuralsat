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


schedulers.register('priority')(Priority())
schedulers.register('lifo')(LIFO())
