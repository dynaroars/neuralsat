from beartype import beartype
from ...core.expression import Expression, Not, Or, constant
from ...tensor.reductions import All, Any, ArgMax
from .labels import label_scores


@beartype
def Misclassification(scores: object, label: object, *, ties: str = 'violation') -> Expression:
    # Express a competing class win under the chosen tie convention.
    scores, selected, competitors = label_scores(scores, label)
    if ties == 'violation':
        return Any(competitors & (scores >= selected), axis=-1)
    if ties == 'ignore':
        return Any(competitors & (scores > selected), axis=-1)
    if ties in ('first', 'last'):
        return ArgMax(scores, tie_break=ties) != constant(label)
    raise ValueError('ties must be violation, ignore, first, or last.')


@beartype
def Dominates(scores: object, label: object, *, margin: object = 0, strict: bool = False) -> Expression:
    # Require the chosen class score to exceed every competitor by the supplied margin.
    scores, selected, competitors = label_scores(scores, label)
    comparison = selected > scores + margin if strict else selected >= scores + margin
    return All(Or(Not(competitors), comparison), axis=-1)
