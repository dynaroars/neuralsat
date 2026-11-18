from beartype import beartype
from ...core.expression import Expression, constant
from ...tensor.reductions import ArgMax


@beartype
def HighestScoringBox(boxes: object, scores: object, *, tie_break: str = 'first') -> Expression:
    # Select a box symbolically using an explicit score tie-breaking rule.
    boxes, scores = constant(boxes), constant(scores)
    if len(boxes.shape) != 2 or boxes.shape[1] != 4 or scores.shape != (boxes.shape[0],):
        raise ValueError('Select one image at a time: boxes shape (anchors, 4), scores shape (anchors,).')
    return boxes[ArgMax(scores, tie_break=tie_break)]
