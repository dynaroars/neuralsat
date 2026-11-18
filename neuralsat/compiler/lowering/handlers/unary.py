from collections.abc import Callable
from dataclasses import dataclass
from beartype import beartype
from ....abstraction.operators import Erf, Exp, Log, Sigmoid, Sqrt, Tanh
from ..engine import Lowerer
from ..operands import operands
from ..registry import numeric
from ....language.core.expression import Expression


@beartype
@dataclass(frozen=True)
class Unary:
    # Bind a scalar nonlinear expression to a configured abstract operator factory.
    factory: Callable

    def __call__(self, builder: Lowerer, expression: Expression) -> str:
        # Lower a scalar nonlinear expression using the configured abstract operator factory.
        return builder.append(expression, self.factory(), operands(builder, expression))


numeric.register('exp')(Unary(Exp))
numeric.register('log')(Unary(Log))
numeric.register('sqrt')(Unary(Sqrt))
numeric.register('sigmoid')(Unary(Sigmoid))
numeric.register('tanh')(Unary(Tanh))
numeric.register('erf')(Unary(Erf))
