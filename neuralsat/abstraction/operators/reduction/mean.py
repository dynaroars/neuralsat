from beartype import beartype
import torch


@beartype
class Mean(torch.nn.Module):
    # Reduce selected tensor axes by their arithmetic mean.
    def __init__(self, axes: tuple[int, ...], keepdims: bool):
        # Store the axes to average and whether their dimensions remain in the result.
        super().__init__()
        if 0 in axes:
            raise ValueError('Reduction cannot mix verification subproblems.')
        self.axes, self.keepdims = axes, keepdims

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        # Average the selected axes with the configured dimension-retention policy.
        return value.mean(self.axes, keepdim=self.keepdims)
