from dataclasses import dataclass
from beartype import beartype
from ....abstraction.operators import Minimum, Scale
from ....abstraction.operators.shape import Concat, Expand, Reshape, ShapeMap
from ....language.core.expression import Expression
from ..engine import Lowerer
from ..registry import numeric


@beartype
@dataclass(frozen=True)
class Extremum:
    # Express elementwise minima and maxima through the shared simplex minimum relaxation.
    sign: int

    def __call__(self, builder: Lowerer, expression: Expression) -> str:
        # Broadcast operands along feature axes and reduce their signed values along a new final axis.
        values = []
        for operand in expression.operands:
            # Pad feature ranks before appending the operand axis without broadcasting the verification batch.
            shape = (1,)*(len(expression.shape)-len(operand.shape))+operand.shape+(1,)
            reshape = Reshape(shape)
            # Coordinate maps copy endpoints directly instead of reconstructing them through center-radius arithmetic.
            reshaped = builder.append(None, ShapeMap(reshape), (builder.numeric(operand),))
            expand = Expand(expression.shape+(1,))
            expanded = builder.append(None, ShapeMap(expand), (reshaped,))
            values.append(builder.append(None, Scale(self.sign), (expanded,)))
        concat = Concat(-1)
        joined = builder.append(None, ShapeMap(concat), tuple(values))
        reduced = builder.append(None, Minimum(), (joined,))
        # Recover maxima by negating the minimum of the negated operands.
        return builder.append(expression, Scale(self.sign), (reduced,))


numeric.register('min')(Extremum(1))
numeric.register('max')(Extremum(-1))
