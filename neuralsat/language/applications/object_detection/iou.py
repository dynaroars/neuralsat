from ...expression import Expression, constant
from ...nonlinear.functions import Max, Min
from ...tensor.operations import Stack, Where


def IoU(left: object, right: object, *, format: str = 'xyxy') -> Expression:
    left, right = __corners(left, format), __corners(right, format)
    width = Max(0, Min(left[..., 2], right[..., 2]) - Max(left[..., 0], right[..., 0]))
    height = Max(0, Min(left[..., 3], right[..., 3]) - Max(left[..., 1], right[..., 1]))
    intersection = width * height
    union = __area(left) + __area(right) - intersection
    return Where(union > 0, intersection / Where(union > 0, union, 1), 0)


def __corners(boxes: object, format: str) -> Expression:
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


def __area(boxes: Expression) -> Expression:
    return Max(0, boxes[..., 2] - boxes[..., 0]) * Max(0, boxes[..., 3] - boxes[..., 1])
