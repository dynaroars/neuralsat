from beartype import beartype
from ....abstraction.operators import ReLU, Scale, Sum
from ....language.core.expression import Expression
from ..engine import Lowerer
from ..registry import numeric


@numeric.register('abs')
@beartype
def absolute(builder: Lowerer, expression: Expression) -> str:
    # Lower absolute values through shared graph operators.
    value = builder.numeric(expression.operands[0])
    negative = builder.append(None, Scale(-1), (value,))
    positive_part = builder.append(None, ReLU(), (value,))
    negative_part = builder.append(None, ReLU(), (negative,))
    return builder.append(expression, Sum(), (positive_part, negative_part))
