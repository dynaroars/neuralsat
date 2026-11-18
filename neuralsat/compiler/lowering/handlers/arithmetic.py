from beartype import beartype
from ....abstraction.operators import Multiply, Pow2, Scale, Sum
from ....abstraction.operators.activation.unary import Unary
from ....abstraction.operators.activation.reciprocal import ReciprocalCurve
from ..engine import Lowerer
from ....language.core.expression import Expression
from ..registry import numeric as registry
from ..operands import operands


@registry.register('+')
@beartype
def addition(builder: Lowerer, expression: Expression) -> str:
    # Translate addition into the shared sum operator.
    return builder.append(expression, Sum(), operands(builder, expression))


@registry.register('-')
@beartype
def subtraction(builder: Lowerer, expression: Expression) -> str:
    # Lower subtraction using a negated final operand and shared summation.
    values = operands(builder, expression)
    last = builder.append(None, Scale(-1), (values[-1],))
    return builder.append(expression, Sum(), (*values[:-1], last))


@registry.register('*')
@beartype
def multiply(builder: Lowerer, expression: Expression) -> str:
    # Lower a product using shared multiplication operators.
    values = operands(builder, expression)
    result = values[0]
    for value in values[1:]:
        result = builder.append(None, Multiply(), (result, value))
    builder.expressions[id(expression)] = result
    return result


@registry.register('/')
@beartype
def division(builder: Lowerer, expression: Expression) -> str:
    # Lower division through a reciprocal relaxation and a product operator.
    left, right = operands(builder, expression)
    inverse = builder.append(None, Unary(ReciprocalCurve()), (right,))
    return builder.append(expression, Multiply(), (left, inverse))


@registry.register('pow')
@beartype
def power(builder: Lowerer, expression: Expression) -> str:
    # Lower a supported constant exponent to its registered power relaxation.
    exponent = expression.operands[1]
    if exponent.operator != 'constant' or exponent.value != 2:
        raise NotImplementedError('CLAD power lowering currently supports the constant exponent two.')
    return builder.append(expression, Pow2(), (builder.numeric(expression.operands[0]),))
