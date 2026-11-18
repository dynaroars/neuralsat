from collections.abc import Hashable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Generic, TypeVar
from beartype import beartype

Key = TypeVar('Key', bound=Hashable)
Value = TypeVar('Value')


@beartype
class Registry(Generic[Key, Value]):
    # Store implementations under unique keys with explicit duplicate and missing-key errors.
    def __init__(self, name: str) -> None:
        # Create an empty implementation table with a name for registration errors.
        self.name = name
        self.__entries: dict[Key, Value] = {}

    def add(self, keys: tuple[Key, ...], value: Value) -> Value:
        # Validate all keys before atomically inserting their shared implementation.
        if not keys or len(set(keys)) != len(keys):
            raise ValueError(f'{self.name}: registration keys must be nonempty and unique.')
        conflicts = set(keys).intersection(self.__entries)
        if conflicts:
            raise ValueError(f'{self.name}: duplicate registration {conflicts!r}.')
        self.__entries.update(dict.fromkeys(keys, value))
        return value

    def register(self, *keys: Key) -> 'Registration[Key, Value]':
        # Prepare a registration while preserving explicit duplicate-key validation.
        return Registration(self, keys)

    def resolve(self, key: Key) -> Value:
        # Return the registered implementation or report unsupported dispatch explicitly.
        try:
            return self.__entries[key]
        except KeyError as error:
            raise NotImplementedError(f'{self.name}: no implementation registered for {key!r}.') from error

    @property
    def entries(self) -> Mapping[Key, Value]:
        # Expose registered implementations through a read-only mapping.
        return MappingProxyType(self.__entries)


@beartype
@dataclass(frozen=True)
class Registration(Generic[Key, Value]):
    # Bind a registered implementation to its previously selected dispatch keys.
    registry: Registry[Key, Value]
    keys: tuple[Key, ...]

    def __call__(self, value: Value) -> Value:
        # Atomically register the implementation under the selected dispatch keys.
        return self.registry.add(self.keys, value)
