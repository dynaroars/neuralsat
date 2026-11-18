from beartype import beartype
import torch


@beartype
class Expand(torch.nn.Module):
    # Broadcast a concrete tensor to the configured target shape.
    def __init__(self, shape: tuple[int, ...]):
        # Store the target shape for concrete broadcasting.
        super().__init__()
        self.shape = shape

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        # Broadcast the input tensor to the stored target shape.
        return value.expand(value.shape[0], *self.shape)
