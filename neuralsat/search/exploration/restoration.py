from beartype import beartype
from ...common.registry import Registry


scorers = Registry('exploration restoration')


@scorers.register('bound')
@beartype
def bound(cover):
    # Prefer completed partitions and then stronger worst bounds with fewer unresolved leaves.
    return not cover.rows, -cover.priority, -len(cover.rows)


@scorers.register('explored')
@beartype
def explored(cover):
    # Prefer completed partitions and then the greatest number of explored alternative descendants.
    return not cover.rows, cover.visited
