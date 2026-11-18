from beartype import beartype
import copy
import torch
from ..affine import Affine


@beartype
class ConvTranspose2d(Affine):
    # Configure convolution bound propagation for a transposed convolution layer.
    def __init__(self, module: torch.nn.ConvTranspose2d) -> None:
        # Configure the inherited convolution machinery for transposed convolution geometry.
        absolute = copy.deepcopy(module)
        absolute.weight = torch.nn.Parameter(module.weight.detach().abs(), requires_grad=False)
        super().__init__(module, absolute)
