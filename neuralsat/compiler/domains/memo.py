from collections import OrderedDict
from beartype import beartype
from ...language.numerics.enclosure_cache import EnclosureCache


@beartype
class IdentityMemo:
    # Bound cached results while retaining their source identities until eviction.
    def __init__(self, capacity: int):
        # Allocate an empty memo whose retained sources prevent object identity reuse.
        if capacity < 0:
            raise ValueError('Cache capacity must be nonnegative.')
        self.capacity = capacity
        self.entries = OrderedDict()

    def get(self, sources, versions=()):
        # Return an existing entry even when its cached result is None.
        key = tuple(id(value) for value in sources), tuple(versions)
        entry = self.entries.get(key)
        if entry is not None:
            self.entries.move_to_end(key)
        return entry

    def put(self, sources, result, versions=()):
        # Retain source objects and evict the oldest entries above the configured capacity.
        sources = tuple(sources)
        key = tuple(id(value) for value in sources), tuple(versions)
        self.entries[key] = (sources, result)
        self.entries.move_to_end(key)
        while len(self.entries) > self.capacity:
            self.entries.popitem(last=False)
        return result


@beartype
class CompilationMemo:
    # Reuse exact input preparation only during one streamed specification compilation.
    def __init__(self, settings):
        # Keep predicate recognition and grouped endpoint data independently bounded.
        self.predicates = IdentityMemo(settings.compiler_predicate_cache_entries)
        self.groups = IdentityMemo(settings.compiler_group_cache_entries)
        self.enclosures = EnclosureCache(settings.literal_enclosure_cache_entries)
