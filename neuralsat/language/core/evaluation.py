from collections.abc import Mapping
from fractions import Fraction
from math import isfinite
from beartype import beartype
from .expression import Expression
from .schema import definition


@beartype
def evaluate(expression: Expression, values: Mapping[str, object], *, approximate: bool = False) -> Fraction | float | bool:
    # Evaluate the expression graph once per shared node under explicit scalar assignments.
    pending = [(expression, False)]
    results = {}
    while pending:
        node, ready = pending.pop()
        key = id(node)
        if key in results:
            continue
        if not ready:
            pending.append((node, True))
            pending.extend((arg, False) for arg in reversed(node.operands))
            continue
        operands = [results[id(arg)] for arg in node.operands]
        result = definition(node.operator).evaluate(node, operands, values, approximate)
        if isinstance(result, float) and not isfinite(result):
            raise OverflowError(f'{node.operator} produced a nonfinite result.')
        results[key] = result
    return results[id(expression)]
