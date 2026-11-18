from beartype import beartype
from ..registry import numeric
from ..constants import tensor_value
from ..engine import Lowerer
from ....language.core.expression import Expression
from ....abstraction.operators import Affine
from ....abstraction.operators.geometry import DecoderBranches, BranchMargin
from ....abstraction.operators.geometry.expressions import Coordinates


@numeric.register('decoder_iou_margin')
@beartype
def decoder_margin(builder: Lowerer, expression: Expression) -> str:
    # Emit the fused decoder operator instead of independently relaxing its constituent expressions.
    offsets, *geometry = expression.operands
    anchors, reference, threshold = (tensor_value(value, builder.settings) for value in geometry)
    branches = DecoderBranches(anchors, reference, threshold, offsets.shape[:-1], builder.settings)
    basis = branches.basis.to(dtype=anchors.dtype)
    coordinates = builder.append(None, Affine(Coordinates(basis), Coordinates(basis.abs())), (builder.numeric(offsets),))
    values = builder.append(None, branches, (coordinates,))
    return builder.append(expression, BranchMargin(), (values,))
