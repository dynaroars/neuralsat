from dataclasses import dataclass
from beartype import beartype
from ....abstraction.operators import Scale, Sum
from ....language.core.expression import Expression
from ..engine import Lowerer
from ..registry import predicates


@predicates.register('and', 'or', 'not', 'all', 'any')
@beartype
def structure(builder: Lowerer, expression: Expression) -> None:
    # Lower the operands of a Boolean structural expression.
    for operand in expression.operands:
        builder.predicate(operand)


@predicates.register('constant')
@beartype
def literal(builder: Lowerer, expression: Expression) -> None:
    # Validate that a literal used as a predicate has Boolean sort.
    if expression.sort != 'Bool':
        raise TypeError('Predicate constants must be Boolean.')


@beartype
@dataclass(frozen=True)
class Comparison:
    # Translate a symbolic comparison into its configured graph relation.
    order: tuple[int, int]

    def __call__(self, builder: Lowerer, expression: Expression) -> None:
        # Translate the configured comparison orientation into its graph predicate or inequality.
        if any(value.sort != 'Real' for value in expression.operands):
            raise NotImplementedError('Numeric comparison lowering requires real operands.')
        values = tuple(builder.numeric(value) for value in expression.operands)
        positive, negative = (values[index] for index in self.order)
        opposite = builder.append(None, Scale(-1), (negative,))
        result = builder.append(None, Sum(), (positive, opposite))
        builder.predicates[id(expression)] = (result, expression.operator)


predicates.register('<', '<=', '=')(Comparison((0, 1)))
predicates.register('>', '>=')(Comparison((1, 0)))
