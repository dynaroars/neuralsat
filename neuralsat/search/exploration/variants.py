from functools import singledispatch
from ..policies.fsb import FSB


@singledispatch
def alternative(policy, rank):
    # Preserve complete partitions for policies without distinct ranked alternatives.
    return policy


@alternative.register(FSB)
def __fsb(policy, rank):
    # Explore a distinct filtered strong branching candidate at each domain.
    return FSB(rank)
