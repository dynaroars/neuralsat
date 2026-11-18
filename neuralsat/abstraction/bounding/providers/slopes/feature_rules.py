from functools import singledispatch
from beartype import beartype
from ....operators.activation.relu import ReLU
from ....operators.activation.prelu import PReLU
from ....operators.batch import BatchLift
from ...intervals.bounds import Bounds


@singledispatch
@beartype
def selected(operator, inputs):
    # Keep all source features unless an operator guarantees that omitted coordinates ignore relaxation parameters.
    return None


@selected.register(ReLU)
@selected.register(PReLU)
@beartype
def rectifier(operator, inputs):
    # Select only source coordinates whose sign can vary within the initial interval.
    return (inputs[0].lower < 0) & (inputs[0].upper > 0)


@selected.register(BatchLift)
@beartype
def lifted(operator, inputs):
    # Preserve model-sample coordinates while delegating the wrapped operator's parameter-dependence rule.
    batch, size = inputs[0].lower.shape[:2]
    merged = tuple(Bounds.from_validated(value.lower.flatten(0, 1), value.upper.flatten(0, 1)) for value in inputs)
    mask = selected(operator.operator, merged)
    return None if mask is None else mask.reshape(batch, size, *mask.shape[1:])


@singledispatch
@beartype
def project(operator, value):
    # Project compressed parameters through the registered operator's feature-independent projection.
    operator.project_slope(value)


@project.register(BatchLift)
@beartype
def project_lifted(operator, value):
    # Project compact scalar parameters without pretending their feature axis is a model-batch axis.
    project(operator.operator, value)
