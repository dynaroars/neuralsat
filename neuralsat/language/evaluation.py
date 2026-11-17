from collections.abc import Mapping
from fractions import Fraction
from math import isfinite, prod

from .expression import Expression, constant
from .nonlinear.evaluation import evaluate_numeric
from .tensor.node import EXTENSIONS


def evaluate(expression: Expression, values: Mapping[str, object], *, approximate: bool = False) -> Fraction | float | bool:
    pending = [(expression, False)]
    results: dict[int, Fraction | float | bool] = {}
    while pending:
        node, ready = pending.pop()
        if node.shape or node.operator in EXTENSIONS or dict(node.attributes).get('dtype', 'real') != 'real':
            raise NotImplementedError('Tensor and application graph evaluation requires the core; scalar evaluation only.')
        key = id(node)
        if key in results:
            continue
        if node.operator == 'constant':
            results[key] = node.value
        elif node.operator == 'symbol':
            value = constant(values[node.value])
            if value.operator != 'constant' or value.sort != node.sort:
                raise TypeError(f'Assignment for {node.value} must be a concrete {node.sort}.')
            results[key] = value.value
        elif ready:
            result = __apply(node.operator, [results[id(arg)] for arg in node.operands], approximate=approximate)
            if isinstance(result, float) and not isfinite(result):
                raise OverflowError(f'{node.operator} produced a nonfinite result.')
            results[key] = result
        else:
            pending.append((node, True))
            pending.extend((arg, False) for arg in reversed(node.operands))
    return results[id(expression)]


def __apply(operator: str, values: list[Fraction | float | bool], *, approximate: bool) -> Fraction | float | bool:
    if operator in ('exp', 'log', 'sqrt', 'sin', 'cos', 'pow', 'abs', 'min', 'max'):
        return evaluate_numeric(operator, values, approximate=approximate)
    if operator == 'and':
        return all(values)
    if operator == 'or':
        return any(values)
    if operator == 'not':
        return not values[0]
    if operator == '+':
        return sum(values, Fraction(0))
    if operator == '*':
        return prod(values, start=Fraction(1))
    if operator == '-':
        return -values[0] if len(values) == 1 else values[0] - values[1]
    left, right = values
    if operator == '/':
        return left / right
    if operator == '=':
        return left == right
    if operator == '<':
        return left < right
    if operator == '<=':
        return left <= right
    if operator == '>':
        return left > right
    if operator == '>=':
        return left >= right
    raise NotImplementedError(f'Unsupported operator: {operator}')
