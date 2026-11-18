from beartype import beartype
import torch


@beartype
class Slice(torch.nn.Module):
    # Apply fixed index selections to concrete tensor inputs.
    def __init__(self, indices: tuple):
        # Store the fixed tensor indices used by the affine selection.
        super().__init__()
        self.indices = indices

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        # Apply the stored fixed indices while preserving the verification batch axis.
        return value[(slice(None), *self.indices)]


@beartype
class Gather(torch.nn.Module):
    # Select concrete tensor values using fixed gather indices.
    def __init__(self, axis: int, indices: torch.Tensor):
        # Store the gather axis and concrete index tensor.
        super().__init__()
        if axis == 0:
            raise ValueError('Gather cannot select verification subproblems.')
        self.axis = axis
        self.register_buffer('indices', indices.to(torch.int64))

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        # Select concrete entries along the stored axis using the fixed index tensor.
        axis = self.axis % value.ndim
        selected = torch.index_select(value, axis, self.indices.flatten())
        return selected.reshape(*value.shape[:axis], *self.indices.shape, *value.shape[axis+1:])
