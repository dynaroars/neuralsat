from beartype import beartype
from .engine import Lowerer
from ...language.core.expression import Expression


@beartype
def operands(builder: Lowerer, expression: Expression) -> tuple[str, ...]:
    # Lower operand expressions and align their shapes for the consuming operator.
    return tuple(builder.numeric(value) for value in expression.operands)
