from collections.abc import Callable
from dataclasses import dataclass
from beartype import beartype
from ....common.registry import Registry

adapters = Registry('Unsupported official VNNLIB expression')


@beartype
@dataclass(frozen=True)
class Adapter:
    # Associate an official parser node type with its translation handler.
    children: Callable
    build: Callable
