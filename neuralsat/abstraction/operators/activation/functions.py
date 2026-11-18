from beartype import beartype
import torch
from .unary import Unary
from .convex import Convex, Square, SquareRoot, Logarithm
from .scurve import SCurve, sigmoid_derivative, tanh_derivative, erf_derivative


@beartype
def Exp() -> Unary:
    # Bind the exponential curve to the shared unary bound operator.
    return Unary(Convex(torch.exp, torch.exp))


@beartype
def Log() -> Unary:
    # Bind the logarithm curve to the shared unary bound operator.
    return Unary(Logarithm())


@beartype
def Sqrt() -> Unary:
    # Bind the square root curve to the shared unary bound operator.
    return Unary(SquareRoot())


@beartype
def Pow2() -> Unary:
    # Bind the square curve to the shared unary bound operator.
    return Unary(Square())


@beartype
def Sigmoid() -> Unary:
    # Bind the sigmoid curve to the shared unary bound operator.
    return Unary(SCurve(torch.sigmoid, sigmoid_derivative))


@beartype
def Tanh() -> Unary:
    # Bind the hyperbolic tangent curve to the shared unary bound operator.
    return Unary(SCurve(torch.tanh, tanh_derivative))


@beartype
def Erf() -> Unary:
    # Bind the error function curve to the shared unary bound operator.
    return Unary(SCurve(torch.erf, erf_derivative))
