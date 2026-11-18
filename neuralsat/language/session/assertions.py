from collections.abc import Mapping
from beartype import beartype

from ..core.expression import Expression, constant


@beartype
def assertions(values: tuple[Expression | bool, ...]) -> tuple[Expression, ...]:
    # Return the validated Boolean assertions associated with this object or submission.
    expressions = tuple(constant(value) for value in values)
    if any(expression.sort != 'Bool' or expression.shape for expression in expressions):
        raise TypeError('Assertions must be scalar Boolean expressions; reduce tensors explicitly with All or Any.')
    return expressions


@beartype
def symbols(expressions: tuple[Expression, ...], *, declared: Mapping[str, Expression] | None = None,
            existing: Mapping[str, Expression] | None = None) -> dict[str, Expression]:
    # Collect declarations while rejecting conflicting symbolic identities.
    found = dict(declared or {})
    known = existing or {}
    for name, symbol in found.items():
        if symbol.operator != 'symbol' or symbol.value != name:
            raise ValueError(f'Invalid declaration for {name!r}.')
        __validate_name(name, symbol, known)
    pending, visited = list(expressions), set()
    while pending:
        expression = pending.pop()
        if id(expression) in visited:
            continue
        visited.add(id(expression))
        if expression.operator == 'symbol':
            name = expression.value
            __validate_name(name, expression, known)
            __validate_name(name, expression, found)
            found[name] = expression
        pending.extend(expression.operands)
    return found


@beartype
def __validate_name(name: str, symbol: Expression, declarations: Mapping[str, Expression]) -> None:
    # Require a valid, unambiguous symbolic declaration name.
    previous = declarations.get(name)
    if previous is not None and previous is not symbol:
        raise ValueError(f'Distinct symbols share the name {name!r}.')
