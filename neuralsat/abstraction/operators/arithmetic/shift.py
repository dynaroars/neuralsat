from beartype import beartype
import torch


@beartype
class Shift(torch.nn.Module):
    # Add a fixed offset to every supplied tensor value.
    def __init__(self, value):
        # Store the fixed offset applied to tensor values.
        super().__init__()
        self.register_buffer('value', value)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        # Add the stored offset to the concrete input tensor.
        return value+self.value
