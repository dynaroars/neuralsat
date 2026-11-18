from beartype import beartype
import torch


@beartype
class Reshape(torch.nn.Module):
    # Reshape feature dimensions while preserving the verification batch.
    def __init__(self, shape):
        # Store the target feature shape used during concrete transformation.
        super().__init__()
        self.shape = tuple(shape)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        # Reshape concrete tensor features according to the stored target dimensions.
        return value.reshape(value.shape[0], *self.shape)
