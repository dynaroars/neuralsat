from dataclasses import dataclass
from beartype import beartype
from ..registry import conditions
from ...relaxation.lowering import Guard


@conditions.register('and', 'all')
@beartype
def conjunction(builder, expression) -> tuple[Guard, ...]:
    # Lower each conjunct into the shared set of asserted graph conditions.
    return tuple(guard for operand in expression.operands
                 for guard in conditions.resolve(operand.operator)(builder, operand))


@conditions.register('constant')
@beartype
def constant(builder, expression) -> tuple[Guard, ...]:
    # Handle a literal Boolean assertion without treating it as a numeric graph value.
    if expression.sort != 'Bool' or expression.value is not True:
        raise NotImplementedError('An explicitly empty background domain is not represented by this bound compiler.')
    return ()


@beartype
@dataclass(frozen=True)
class Comparison:
    # Translate a symbolic comparison into its configured graph relation.
    signs: tuple[int, ...]

    def __call__(self, builder, expression) -> tuple[Guard, ...]:
        # Translate the configured comparison orientation into its graph predicate or inequality.
        builder.predicate(expression)
        name, _ = builder.predicates[id(expression)]
        return tuple(Guard(name, sign) for sign in self.signs)


conditions.register('<', '<=', '>', '>=')(Comparison((1,)))
conditions.register('=')(Comparison((1, -1)))
