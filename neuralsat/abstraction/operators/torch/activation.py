from beartype import beartype
import torch
from ..base import Operator
from ..activation import PReLU, ReLU, Sigmoid, Softmax, Tanh
from ..conversion import register


@register(torch.nn.ReLU)
@beartype
def relu(module: torch.nn.ReLU) -> ReLU:
    # Adapt a ReLU operation to the shared bound representation.
    return ReLU()


@register(torch.nn.PReLU)
@beartype
def prelu(module: torch.nn.PReLU) -> PReLU:
    # Adapt a PyTorch PReLU while retaining its learned negative slopes.
    return PReLU(module.weight)


@register(torch.nn.LeakyReLU)
@beartype
def leaky_relu(module: torch.nn.LeakyReLU) -> PReLU:
    # Adapt a PyTorch leaky ReLU while retaining its negative slope.
    return PReLU(float(module.negative_slope))


@register(torch.nn.Sigmoid)
@beartype
def sigmoid(module: torch.nn.Sigmoid) -> Operator:
    # Adapt a sigmoid operation to the shared unary relaxation.
    return Sigmoid()


@register(torch.nn.Tanh)
@beartype
def tanh(module: torch.nn.Tanh) -> Operator:
    # Adapt a hyperbolic tangent module to the shared unary relaxation.
    return Tanh()


@register(torch.nn.Softmax)
@beartype
def softmax(module: torch.nn.Softmax) -> Softmax:
    # Adapt a softmax module while retaining its normalization axis.
    return Softmax(module.dim)
