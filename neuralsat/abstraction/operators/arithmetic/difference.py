from beartype import beartype
from ..base import Operator
from ...bounding.intervals.bounds import Bounds


@beartype
class Difference(Operator):
    # Propagate exact subtraction between two graph inputs.
    def interval(self, left: Bounds, right: Bounds) -> Bounds:
        # Enclose input subtraction over the supplied input intervals.
        return Bounds(left.lower - right.upper, left.upper - right.lower)

    def backward(self, wedge, inputs, slope):
        # Propagate objective coefficients through input subtraction and accumulate the affine intercept.
        return (wedge, -wedge), wedge.new_zeros(wedge.shape[:2])
