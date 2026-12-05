from beartype import beartype
from ....abstraction.operators.relational import GlobalRobustness
from ..registry import relaxations
from ...relaxation.lowering import Guard, Relaxation
from ...domains.inference import couplings
from ...relaxation.sector import difference_certificate
from math import prod
from .gr_objective import GRObjective
from ...relaxation.objectives import ClassDifferenceRows
from ....abstraction.bounding.joint import tighten


@relaxations.register('global_robustness')
@beartype
def global_robustness(builder, expression) -> Relaxation:
    # Lower the multiclass source margin and destination guards into shared constrained bounds.
    left, right = expression.operands
    labels = dict(expression.attributes)
    operator = GlobalRobustness(left.shape[-1], labels['source'], labels['destination'])
    source, destination, minimum = operator.relaxation()
    source_gaps = builder.append(None, source, (builder.numeric(left),))
    destination_gaps = builder.append(None, destination, (builder.numeric(right),))
    # Use the smallest source-versus-competitor margin as the multiclass quantity.
    output = builder.append(None, minimum, (source_gaps,))
    count = prod(left.shape[:-1])
    # Bound the change in the source-to-destination margin as an additional upper bound.
    coefficient = ClassDifferenceRows(left.shape, labels['source'], labels['destination'],
                                      builder.settings.intermediate_chunk_size)
    objective = GRObjective(count, left.shape[-1], labels['source'], labels['destination'])
    certificates = difference_certificate(builder, left, right, coefficient,
                                           couplings(builder.specification, builder.settings), objective)
    # Require the destination class to win and apply zero for an empty transition.
    return Relaxation(output, (Guard(destination_gaps, -1, local=True),), 0., certificates, tighten)
