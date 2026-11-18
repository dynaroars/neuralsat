from collections.abc import Mapping
from functools import singledispatch
import torch
from beartype import beartype


@singledispatch
@beartype
def validate(expected: object, actual: object, name: str) -> None:
    # Dispatch strict checkpoint validation for the expected state representation.
    if type(actual) is not type(expected):
        raise TypeError(f'State entry {name!r} has a different type from the model definition.')


@validate.register(torch.Tensor)
@beartype
def tensor(expected: torch.Tensor, actual: object, name: str) -> None:
    # Validate a stored tensor against the expected shape and representation.
    if not isinstance(actual, torch.Tensor):
        raise TypeError(f'State entry {name!r} must be a tensor.')
    if expected.shape != actual.shape:
        raise ValueError(f'State entry {name!r} has shape {tuple(actual.shape)}, expected {tuple(expected.shape)}.')
    if expected.dtype != actual.dtype or expected.layout != actual.layout:
        raise TypeError(f'State entry {name!r} changes storage dtype or layout; implicit conversion is forbidden.')


@validate.register(tuple)
@validate.register(list)
@beartype
def sequence(expected: tuple | list, actual: object, name: str) -> None:
    # Validate sequence lengths and their corresponding state entries.
    if type(actual) is not type(expected) or len(expected) != len(actual):
        raise ValueError(f'State entry {name!r} has a different sequence structure.')
    for index, (left, right) in enumerate(zip(expected, actual, strict=True)):
        validate(left, right, f'{name}[{index}]')


@validate.register(Mapping)
@beartype
def mapping(expected: Mapping, actual: object, name: str) -> None:
    # Validate mapping keys and each corresponding stored value.
    if not isinstance(actual, Mapping):
        raise TypeError(f'State entry {name!r} must be a mapping.')
    missing, unexpected = expected.keys() - actual.keys(), actual.keys() - expected.keys()
    if missing or unexpected:
        raise ValueError(f'State entry {name!r}: missing {sorted(missing)}, unexpected {sorted(unexpected)}.')
    for key in expected:
        validate(expected[key], actual[key], f'{name}.{key}')
