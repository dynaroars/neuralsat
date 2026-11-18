from beartype import beartype
import torch


@beartype
class ReduceSum(torch.nn.Module):
    # Sum selected feature axes without reducing the verification batch.
    def __init__(self, axes: tuple[int, ...], keepdims: bool):
        # Select reduction axes and whether to retain their singleton dimensions.
        super().__init__()
        self.axes, self.keepdims = axes, keepdims

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        # Sum the configured feature axes and preserve the tensor when no axes are selected.
        if not self.axes:
            return value
        return value.sum(dim=self.axes, keepdim=self.keepdims)
