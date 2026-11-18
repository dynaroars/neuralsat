from beartype import beartype
from ...core.expression import Expression, constant
from ...tensor.data import constant_elements
from ...tensor.operations import Gather, Reshape
from ...tensor.shape import broadcast


@beartype
def label_scores(scores: object, label: object) -> tuple[Expression, Expression, Expression]:
    # Select designated class scores with validated label and batch shapes.
    scores, label = constant(scores), constant(label)
    if scores.sort != 'Real' or not scores.shape or scores.shape[-1] == 0:
        raise ValueError('Class scores require a nonempty final class axis.')
    count = scores.shape[-1]
    if label.operator == 'constant':
        if label.sort != 'Real' or label.value.denominator != 1 or not 0 <= label.value < count:
            raise ValueError('Class label must be an integer within the class axis.')
        selected = scores[..., int(label.value):int(label.value) + 1]
    else:
        dtype = dict(label.attributes).get('dtype', dict(label.attributes).get('source_dtype'))
        if label.operator == 'tensor_constant':
            if label.sort != 'Real' or any(item.value.denominator != 1 or not 0 <= item.value < count for item in constant_elements(label)):
                raise ValueError('Class labels must be valid integer indices.')
        elif dtype not in ('int32', 'int64'):
            raise TypeError('Symbolic class labels require an integer dtype.')
        if broadcast(label.shape, scores.shape[:-1]) != scores.shape[:-1]:
            raise ValueError('Class labels must broadcast to the batch shape.')
        label = Reshape(label, (1,) * (len(scores.shape) - 1 - len(label.shape)) + label.shape + (1,))
        selected = Gather(scores, label)
    classes = constant(list(range(count)))
    return scores, selected, classes != label
