from beartype import beartype
from ...core.expression import Expression, constant
from ...nonlinear.functions import Max, Min
from ...tensor.operations import Stack, Where


@beartype
def IoU(left: object, right: object, *, format: str = 'xyxy') -> Expression:
    # Construct intersection-over-union with explicit coordinate and zero-union semantics.
    intersection, area_sum = __geometry(left, right, format)
    union = area_sum - intersection
    return Where(union > 0, intersection / Where(union > 0, union, 1), 0)


@beartype
def IoUMargin(left: object, right: object, *, threshold: object, format: str = 'xyxy') -> Expression:
    # Construct the intersection-and-area margin for an IoU threshold.
    intersection, area_sum = __geometry(left, right, format)
    threshold = constant(threshold)
    if threshold.sort != 'Real':
        raise TypeError('IoU thresholds must be numeric.')
    return (1 + threshold) * intersection - threshold * area_sum


@beartype
def __geometry(left: object, right: object, format: str) -> tuple[Expression, Expression]:
    # Validate box shapes and normalize their coordinate representation.
    left, right = __corners(left, format), __corners(right, format)
    width = Max(0, Min(left[..., 2], right[..., 2]) - Max(left[..., 0], right[..., 0]))
    height = Max(0, Min(left[..., 3], right[..., 3]) - Max(left[..., 1], right[..., 1]))
    intersection = width * height
    return intersection, __area(left) + __area(right)


@beartype
def __corners(boxes: object, format: str) -> Expression:
    # Convert the selected box format into corner coordinates.
    boxes = constant(boxes)
    if boxes.sort != 'Real' or not boxes.shape or boxes.shape[-1] != 4:
        raise ValueError('Boxes must have a final axis of four numeric coordinates.')
    if format == 'xyxy':
        return boxes
    if format == 'xywh':
        return Stack(boxes[..., 0], boxes[..., 1], boxes[..., 0] + boxes[..., 2], boxes[..., 1] + boxes[..., 3], axis=-1)
    if format == 'cxcywh':
        return Stack(boxes[..., 0] - boxes[..., 2] / 2, boxes[..., 1] - boxes[..., 3] / 2,
                     boxes[..., 0] + boxes[..., 2] / 2, boxes[..., 1] + boxes[..., 3] / 2, axis=-1)
    raise ValueError('Box format must be xyxy, xywh, or cxcywh.')


@beartype
def __area(boxes: Expression) -> Expression:
    # Compute box area from nonnegative coordinate extents.
    return Max(0, boxes[..., 2] - boxes[..., 0]) * Max(0, boxes[..., 3] - boxes[..., 1])
