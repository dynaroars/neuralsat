from collections.abc import Callable
from dataclasses import dataclass
from beartype import beartype
from ...common.registry import Registry
from ...common.discovery import discover

operations = Registry('Language operation')


@beartype
def unevaluated(node, operands, values, approximate):
    # Reject scalar evaluation for an operation without a registered evaluator.
    raise NotImplementedError(f'{node.operator}: no concrete evaluator is registered.')


@beartype
@dataclass(frozen=True)
class Operation:
    # Associate a language operation with its result sort, validator, and evaluator.
    sort: str
    validate: Callable
    evaluate: Callable = unevaluated
    empty_value: float = float("-inf")


@beartype
def definition(name: str) -> Operation:
    # Resolve the registered contract for a symbolic operation.
    discover(__package__+'.definitions')
    return operations.resolve(name)
