from dataclasses import dataclass

from .expression import Expression
from .precision import FloatEnclosure, enclose
from .tensor.data import constant_elements


@dataclass(frozen=True, slots=True, eq=False)
class ConstantEnclosure:
    original: Expression
    interval: FloatEnclosure
    flat_index: int | None = None


def enclose_constants(assertions: tuple[Expression, ...], *, dtype: str) -> tuple[ConstantEnclosure, ...]:
    if dtype not in ('float32', 'float64'):
        raise ValueError('Enclosures currently support float32 and float64.')
    pending = list(reversed(assertions))
    visited: set[int] = set()
    constants = []
    while pending:
        expression = pending.pop()
        if id(expression) in visited:
            continue
        visited.add(id(expression))
        if expression.operator == 'tensor_constant' and 'storage_bytes' in dict(expression.attributes):
            if expression.sort == 'Real':
                constants.extend(ConstantEnclosure(expression, enclose(value.value, dtype=dtype), index)
                                 for index, value in enumerate(constant_elements(expression)))
            continue
        if expression.operator == 'constant' and expression.sort == 'Real':
            constants.append(ConstantEnclosure(expression, enclose(expression.value, dtype=dtype)))
        pending.extend(reversed(expression.operands))
    return tuple(constants)
