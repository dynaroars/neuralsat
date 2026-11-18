from beartype import beartype
import torch


@beartype
class Permute(torch.nn.Module):
    # Reorder feature axes while retaining the verification batch dimension.
    def __init__(self, axes: tuple[int, ...]):
        # Store the axis ordering used to rearrange feature coordinates.
        super().__init__()
        if axes[0] != 0:
            raise ValueError('Permutation must preserve the verification batch axis.')
        self.axes = axes

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        # Reorder feature axes without moving the verification batch axis.
        return value.permute(self.axes)
