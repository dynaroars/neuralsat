from beartype import beartype
from ..engine import Lowerer
from ....language.core.expression import Expression
from ..registry import numeric as registry


@registry.register('symbol')
@beartype
def symbol(builder: Lowerer, expression: Expression) -> str:
    # Bind a symbolic tensor to its validated graph input.
    return builder.symbol(expression)


@registry.register('constant', 'tensor_constant')
@beartype
def constant(builder: Lowerer, expression: Expression) -> str:
    # Emit a fixed graph tensor for a symbolic constant.
    return builder.constant(expression)
