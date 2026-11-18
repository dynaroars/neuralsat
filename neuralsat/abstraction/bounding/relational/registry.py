from functools import singledispatch
from ....settings import DEFAULTS
from ...operators.activation import ReLU
from ...operators.batch import BatchLift
from ...operators.relational.relu import PairedReLU


@singledispatch
def paired(operator, settings=DEFAULTS):
    # Resolve the shared paired-execution relaxation for an operator.
    return None


@paired.register(ReLU)
def __relu(operator, settings=DEFAULTS):
    # Construct a paired ReLU relaxation with the configured initial sharing fraction.
    return PairedReLU(settings.diffpoly_fraction)


@paired.register(BatchLift)
def __lift(operator, settings=DEFAULTS):
    # Delegate paired-operator classification through the verification-batch wrapper.
    return paired(operator.operator, settings)
