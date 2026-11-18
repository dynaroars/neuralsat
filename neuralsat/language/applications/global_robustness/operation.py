from beartype import beartype
from ...core.expression import Expression, constant
from ...tensor.node import node


@beartype
def GlobalRobustness(scores_x: object, scores_y: object, *, source: int, destination: int) -> Expression:
    # Construct the directed robustness quantity from two score tensors and distinct class labels.
    left, right = constant(scores_x), constant(scores_y)
    return node('global_robustness', (left, right), left.shape[:-1], source=source, destination=destination)
