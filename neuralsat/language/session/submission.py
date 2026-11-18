from collections.abc import Mapping
from dataclasses import dataclass
from functools import singledispatch
from beartype import beartype

from .assertions import assertions, symbols
from ..core.expression import Expression
from ..specification import Specification


@beartype
@dataclass(frozen=True)
class Submission:
    # Bundle validated assertions, symbol bindings, and imported specifications.
    assertions: tuple[Expression, ...]
    symbols: Mapping[str, Expression]
    imports: tuple[Specification, ...] = ()


@singledispatch
def submission(value: object) -> Submission:
    # Adapt a supported solver submission into assertions and declarations.
    raise TypeError(f'Cannot assert {type(value).__name__}; expected a Boolean expression or Specification.')


@submission.register(Expression)
@submission.register(bool)
@beartype
def __expression(value: Expression | bool) -> Submission:
    # Collect a Boolean expression together with its referenced symbolic declarations.
    return Submission(assertions((value,)), {})


@submission.register(Specification)
@beartype
def __specification(value: Specification) -> Submission:
    # Preserve an imported specification's assertions and declaration metadata.
    if value.network is not None:
        from ..models.binding import bind
        bound = bind(value, value.network)
        return Submission(bound, symbols(bound), (value,))
    return Submission(value.assertions, value.symbols, (value,))


@beartype
def collect(values: tuple[object, ...], existing: Mapping[str, Expression]) -> Submission:
    # Validate a group of submissions before exposing its combined assertions and declarations.
    expressions, imports, declared = [], [], {}
    for value in values:
        item = submission(value)
        additions = symbols(item.assertions, declared=item.symbols, existing=existing)
        symbols((), declared=additions, existing=declared)
        expressions.extend(item.assertions)
        imports.extend(item.imports)
        declared.update(additions)
    return Submission(tuple(expressions), declared, tuple(imports))
