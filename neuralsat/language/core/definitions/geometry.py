from beartype import beartype
from math import prod
from ..schema import Operation, operations
from ..validation import Arity, Extension
from ...tensor.shape import broadcast
from ...tensor.data import constant_elements


@beartype
def decoder_margin(expression) -> None:
    # Validate the operand shapes and attributes of a fused decoder-margin expression.
    Extension(Arity(4, 4))(expression)
    offsets, anchors, reference, threshold = expression.operands
    if expression.sort != 'Real' or any(value.sort != 'Real' for value in expression.operands):
        raise TypeError('Decoder margin operands must be numeric.')
    if offsets.shape[-1:] != (4,) or expression.shape != offsets.shape[:-1] or prod(expression.shape) == 0:
        raise ValueError('Decoder margin shape must match the offset feature axes.')
    if anchors.shape[-1:] != (4,) or broadcast(offsets.shape, anchors.shape) != offsets.shape:
        raise ValueError('Anchor and offset shapes do not agree.')
    if reference.shape != (4,) or threshold.shape:
        raise ValueError('Decoder margin requires an xyxy reference box and constant threshold in [0, 1].')
    level = tuple(constant_elements(threshold))
    if len(level) != 1 or not 0 <= level[0].value <= 1:
        raise ValueError('Decoder margin threshold must lie in [0, 1].')
    coordinates = tuple(value.value for value in constant_elements(reference))
    if coordinates[2] <= coordinates[0] or coordinates[3] <= coordinates[1]:
        raise ValueError('The reference box must have positive area.')
    geometry = tuple(constant_elements(anchors))
    if any(value.value <= 0 for index, value in enumerate(geometry) if index % 4 >= 2):
        raise ValueError('Anchor widths and heights must be positive.')


operations.register('decoder_iou_margin')(Operation('Real', decoder_margin))
