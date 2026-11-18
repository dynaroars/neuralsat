from beartype import beartype
from ....abstraction.operators import Affine
from ....abstraction.operators.shape.reduction import ReduceSum
from ....language.core.expression import Expression
from ..engine import Lowerer
from ..operands import operands
from ..registry import numeric


@numeric.register('sum')
@beartype
def summation(builder: Lowerer, expression: Expression) -> str:
    # Lower an axis reduction while preserving the verification batch dimension.
    attributes = dict(expression.attributes)
    axes = tuple(axis+1 for axis in attributes['axis'])
    operator = Affine(ReduceSum(axes, attributes['keepdims']))
    return builder.append(expression, operator, operands(builder, expression))
