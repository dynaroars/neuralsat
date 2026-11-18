from beartype import beartype
import torch


@beartype
class Concat(torch.nn.Module):
    # Concatenate concrete tensor inputs along a configured axis.
    def __init__(self, axis: int):
        # Select the tensor axis used to join all operands.
        super().__init__()
        if axis == 0:
            raise ValueError('Concatenation cannot mix verification batches.')
        self.axis = axis

    def forward(self, *values: torch.Tensor) -> torch.Tensor:
        # Concatenate all concrete operands along the stored axis.
        return torch.cat(values, dim=self.axis)
