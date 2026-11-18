from functools import singledispatch
from beartype import beartype
from ....operators.batch import BatchLift
from ....representation.wedges.patch import PatchWedge


@singledispatch
@beartype
def spatial(operator, wedge):
    # Share spatial objective rows only while the actual propagated coefficients retain patch geometry.
    return isinstance(wedge, PatchWedge)


@spatial.register(BatchLift)
@beartype
def lifted(operator, wedge):
    # Require channel and spatial axes after every wrapped model-batch axis is removed.
    if not isinstance(wedge, PatchWedge) or len(wedge.feature_shape) < 4:
        return False
    from ....representation.wedges.batch import merge
    return spatial(operator.operator, merge(wedge))
