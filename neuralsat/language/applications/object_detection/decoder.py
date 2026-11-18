from beartype import beartype
from ...core.expression import Expression, constant
from ...tensor.node import node
from ...tensor.shape import broadcast


@beartype
def DecoderIoUMargin(offsets: object, *, anchors: object, reference_box: object,
                     threshold: object) -> Expression:
    # Construct a fused decoder margin with explicit anchors, reference geometry, and threshold.
    values = tuple(constant(value) for value in (offsets, anchors, reference_box, threshold))
    offsets, anchors, reference, threshold = values
    if any(value.sort != 'Real' for value in values) or offsets.shape[-1:] != (4,):
        raise ValueError('DecoderIoUMargin requires numeric offsets with a final axis of four.')
    if anchors.shape[-1:] != (4,) or broadcast(offsets.shape, anchors.shape) != offsets.shape:
        raise ValueError('Anchor geometry must broadcast to the offset shape.')
    if reference.shape != (4,) or threshold.shape:
        raise ValueError('Supply one xyxy reference box and a scalar IoU threshold.')
    if any(value.operator not in ('constant', 'tensor_constant') for value in values[1:]):
        raise ValueError('Anchors, reference geometry, and threshold must be concrete constants.')
    return node('decoder_iou_margin', values, offsets.shape[:-1])
