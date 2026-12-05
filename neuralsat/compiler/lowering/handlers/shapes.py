from beartype import beartype
from ....abstraction.operators import MatMul
from ....abstraction.operators.shape import Concat, Reshape, ShapeMap, Slice
from ..engine import Lowerer
from ....language.core.expression import Expression
from ..registry import numeric as registry
from ..operands import operands


@registry.register('reshape')
@beartype
def reshape(builder: Lowerer, expression: Expression) -> str:
    # Lower the requested shape transformation without changing the element order.
    return builder.append(expression, ShapeMap(Reshape(expression.shape)), operands(builder, expression))


@registry.register('index')
@beartype
def indexing(builder: Lowerer, expression: Expression) -> str:
    # Lower static symbolic indices into a shared affine selection operator.
    indices = []
    for entry in dict(expression.attributes)['indices']:
        kind, *parameters = entry
        constructors = {'integer': int, 'slice': slice, 'newaxis': newaxis}
        if kind not in constructors:
            raise NotImplementedError('Dynamic indexing lowering is not integrated yet.')
        indices.append(constructors[kind](*parameters))
    return builder.append(expression, ShapeMap(Slice(tuple(indices))), operands(builder, expression))


@beartype
def newaxis() -> None:
    # Represent an inserted tensor dimension in a static index specification.
    return None


@registry.register('concat')
@beartype
def concat(builder: Lowerer, expression: Expression) -> str:
    # Import concatenation with its declared tensor axis.
    axis = dict(expression.attributes)['axis']+1
    return builder.append(expression, ShapeMap(Concat(axis)), operands(builder, expression))


@registry.register('matmul')
@beartype
def matmul(builder: Lowerer, expression: Expression) -> str:
    # Lower matrix multiplication to the shared bilinear bound operator.
    return builder.append(expression, MatMul(), operands(builder, expression))
