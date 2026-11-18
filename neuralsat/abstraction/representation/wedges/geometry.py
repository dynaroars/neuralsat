from beartype import beartype
from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import torch


__active = ContextVar('sparse_geometry_cache', default=None)


@beartype
@dataclass(frozen=True)
class Geometry:
    # Retain only integer convolution topology shared by changing differentiable coefficient values.
    source: torch.Tensor
    positions: torch.Tensor
    source_entries: torch.Tensor
    weight_entries: torch.Tensor
    reduction: torch.Tensor
    output_channels: torch.Tensor

    @property
    def bytes(self):
        # Conservatively count every retained topology tensor against the shared cache allowance.
        return sum(value.untyped_storage().nbytes() for value in self.__dict__.values())


@beartype
class GeometryCache:
    # Bound all topology maps in one abstraction execution by a shared least-recently-used byte allowance.
    def __init__(self, limit):
        # Initialize an empty cache that never retains floating-point values or their autograd graph.
        self.limit, self.bytes = limit, 0
        self.entries = OrderedDict()

    def get(self, key):
        # Refresh a topology map only when the complete source and convolution geometry match.
        value = self.entries.get(key)
        if value is not None:
            self.entries.move_to_end(key)
        return value

    def put(self, key, value):
        # Evict older maps before admitting a topology that fits within the total byte budget.
        if value.bytes > self.limit:
            return
        previous = self.entries.pop(key, None)
        if previous is not None:
            self.bytes -= previous.bytes
        while self.entries and self.bytes+value.bytes > self.limit:
            _, previous = self.entries.popitem(last=False)
            self.bytes -= previous.bytes
        self.entries[key] = value
        self.bytes += value.bytes


@beartype
def current():
    # Return the current execution's topology cache without creating cross-run global tensor storage.
    return __active.get()


@contextmanager
@beartype
def scope(limit):
    # Share nested maps only under the same budget and release all entries after the outer execution.
    previous = current()
    cache = previous if previous is not None and previous.limit == limit else GeometryCache(limit)
    token = __active.set(cache)
    try:
        yield cache
    finally:
        __active.reset(token)
