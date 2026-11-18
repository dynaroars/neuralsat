from beartype import beartype
import torch
from ...bounding.intervals.bounds import Bounds


@beartype
class Convex:
    # Construct tangent and secant envelopes from a scalar function and its derivative.
    def __init__(self, function, derivative, orientation=1):
        # Bind the scalar function, its derivative, and its convexity orientation.
        self.function, self.derivative, self.orientation = function, derivative, orientation

    def interval(self, value: Bounds) -> Bounds:
        # Enclose the configured convex curve over the supplied input intervals.
        left, right = self.function(value.lower), self.function(value.upper)
        return Bounds(torch.minimum(left, right), torch.maximum(left, right))

    def planes(self, lower: torch.Tensor, upper: torch.Tensor, position: torch.Tensor | int | float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # Construct lower and upper affine planes over the supplied input interval.
        point = lower+position*(upper-lower)
        tangent = self.derivative(point)
        tangent_bias = self.function(point)-tangent*point
        width = upper-lower
        secant = (self.function(upper)-self.function(lower))/torch.where(width > 0, width, 1.)
        secant = torch.where(width > 0, secant, tangent)
        secant_bias = self.function(lower)-secant*lower
        lines = {1: (tangent, tangent_bias, secant, secant_bias), -1: (secant, secant_bias, tangent, tangent_bias)}
        return lines[self.orientation]


@beartype
class Square(Convex):
    # Enclose the square function, including intervals that cross zero.
    def __init__(self):
        # Bind the square function and its slope to the convex-envelope construction.
        super().__init__(torch.square, square_derivative)

    def interval(self, value: Bounds) -> Bounds:
        # Enclose the square function over the supplied input intervals.
        left, right = value.lower.square(), value.upper.square()
        crossing = (value.lower <= 0) & (value.upper >= 0)
        return Bounds(torch.where(crossing, 0., torch.minimum(left, right)), torch.maximum(left, right))


@beartype
def square_derivative(value):
    # Evaluate the derivative of the square function.
    return 2*value


@beartype
def log_derivative(value):
    # Evaluate the reciprocal slope of the logarithm.
    return value.reciprocal()


@beartype
def sqrt_derivative(value):
    # Evaluate the square-root slope on its supported domain.
    return 0.5/value.sqrt()


@beartype
class SquareRoot(Convex):
    # Enclose square roots on their valid nonnegative domain.
    def __init__(self):
        # Bind square-root evaluation and its slope to the concave-envelope construction.
        super().__init__(torch.sqrt, sqrt_derivative, -1)

    def interval(self, value: Bounds) -> Bounds:
        # Enclose the square root over the supplied input intervals.
        if (value.lower < 0).any():
            raise ValueError('Square root requires nonnegative inputs.')
        return super().interval(value)

    def planes(self, lower: torch.Tensor, upper: torch.Tensor, position: torch.Tensor | int | float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # Construct lower and upper affine planes over the supplied input interval.
        if (lower < 0).any():
            raise ValueError('Square root requires nonnegative inputs.')
        point = lower+position*(upper-lower)
        point = torch.where(point > 0, point, torch.where(upper > 0, upper, 1.))
        tangent = 0.5/point.sqrt()
        width = upper-lower
        secant = (upper.sqrt()-lower.sqrt())/torch.where(width > 0, width, 1.)
        secant = torch.where(width > 0, secant, 0.)
        tangent = torch.where(width > 0, tangent, 0.)
        return secant, lower.sqrt()-secant*lower, tangent, torch.where(width > 0, point.sqrt()-tangent*point, lower.sqrt())


@beartype
class Logarithm(Convex):
    # Enclose logarithms on their valid positive domain.
    def __init__(self):
        # Bind logarithm evaluation and its slope to the concave-envelope construction.
        super().__init__(torch.log, log_derivative, -1)

    def interval(self, value: Bounds) -> Bounds:
        # Enclose the logarithm over the supplied input intervals.
        if (value.lower <= 0).any():
            raise ValueError('Logarithm requires positive inputs.')
        return super().interval(value)
