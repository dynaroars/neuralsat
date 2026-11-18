from beartype import beartype
from ...core.expression import And, Expression, constant
from ...nonlinear.functions import Abs
from ...tensor.reductions import All, Sum
from ..classification import Dominates


@beartype
def Nearby(left: object, right: object, epsilon: object, *, norm: str = 'linf') -> Expression:
    # Express the selected norm constraint between two symbolic inputs.
    left, right, epsilon = constant(left), constant(right), constant(epsilon)
    if left.shape != right.shape:
        raise ValueError('Nearby inputs must have identical shapes.')
    if epsilon.operator != 'constant' or epsilon.sort != 'Real' or epsilon.value < 0:
        raise ValueError('Distance epsilon must be a concrete nonnegative scalar.')
    difference = left - right
    if norm == 'linf':
        return All(Abs(difference) <= epsilon)
    if norm == 'l1':
        return Sum(Abs(difference)) <= epsilon
    if norm == 'l2':
        return Sum(difference**2) <= epsilon**2
    raise ValueError('Supported distances are linf, l1, and l2.')


@beartype
def SourceToDestination(scores: object, nearby_scores: object, *, source: int, destination: int,
                        margin: object = 0, destination_strict: bool = False) -> Expression:
    # Require source-class dominance at one input and destination-class dominance at the other.
    if type(source) is not int or type(destination) is not int or source == destination:
        raise ValueError('Source and destination must be distinct integer class labels.')
    scores, nearby_scores = constant(scores), constant(nearby_scores)
    if scores.shape != nearby_scores.shape:
        raise ValueError('Source and destination scores must have identical shapes.')
    return And(All(Dominates(scores, source, margin=margin)),
               All(Dominates(nearby_scores, destination, strict=destination_strict)))
