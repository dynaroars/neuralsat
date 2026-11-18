from beartype import beartype
import torch
from ..linear import Linear
from ..conversion import register


@register(torch.nn.Linear)
@beartype
def linear(module: torch.nn.Linear) -> Linear:
    # Adapt a linear module using its fixed weights and bias.
    return Linear(module.weight, module.bias)
