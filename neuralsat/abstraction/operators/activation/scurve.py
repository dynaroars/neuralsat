from beartype import beartype
import torch
from ...bounding.intervals.bounds import Bounds
from ....settings import DEFAULTS


@beartype
class SCurve:
    # Construct affine envelopes for activations with convex and concave regions.
    def __init__(self, function, derivative):
        # Bind the S-shaped activation and its derivative for tangent construction.
        self.function, self.derivative = function, derivative

    def interval(self, value: Bounds) -> Bounds:
        # Enclose the configured S-shaped curve over the supplied input intervals.
        return Bounds(self.function(value.lower), self.function(value.upper))

    def planes(self, lower: torch.Tensor, upper: torch.Tensor, position: torch.Tensor | int | float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # Construct lower and upper affine planes over the supplied input interval.
        width = upper-lower
        secant = (self.function(upper)-self.function(lower))/torch.where(width > 0, width, 1.)
        center = lower+position*width
        tangent = self.derivative(center)
        secant = torch.where(width > 0, secant, tangent)
        intercept = self.function(lower)-secant*lower
        low_left, low_right = lower, torch.minimum(upper, torch.zeros_like(upper))
        high_left, high_right = torch.maximum(lower, torch.zeros_like(lower)), upper
        for _ in range(DEFAULTS.tangent_iterations):
            t = (low_left+low_right)/2
            residual = self.derivative(t)*(upper-t)+self.function(t)-self.function(upper)
            low_left, low_right = torch.where(residual <= 0, t, low_left), torch.where(residual > 0, t, low_right)
            t = (high_left+high_right)/2
            residual = self.derivative(t)*(lower-t)+self.function(t)-self.function(lower)
            high_left, high_right = torch.where(residual < 0, t, high_left), torch.where(residual >= 0, t, high_right)
        lower_point = torch.minimum(center, low_left)
        upper_point = torch.maximum(center, high_right)
        low_k, high_k = self.derivative(lower_point), self.derivative(upper_point)
        low_b = self.function(lower_point)-low_k*lower_point
        high_b = self.function(upper_point)-high_k*upper_point
        lower_secant = (lower >= 0) | (self.derivative(lower)*width >= self.function(upper)-self.function(lower))
        upper_secant = (upper <= 0) | (self.derivative(upper)*width >= self.function(upper)-self.function(lower))
        low_k = torch.where(lower_secant, secant, low_k)
        low_b = torch.where(lower_secant, intercept, low_b)
        high_k = torch.where(upper_secant, secant, high_k)
        high_b = torch.where(upper_secant, intercept, high_b)
        return low_k, low_b, high_k, high_b


@beartype
def sigmoid_derivative(value):
    # Evaluate the sigmoid slope from its probability value.
    probability = value.sigmoid()
    return probability*(1-probability)


@beartype
def tanh_derivative(value):
    # Evaluate the hyperbolic tangent slope from its output value.
    return 1-value.tanh().square()


@beartype
def erf_derivative(value):
    # Evaluate the derivative of the error function.
    return 2/torch.pi**0.5 * (-value.square()).exp()
