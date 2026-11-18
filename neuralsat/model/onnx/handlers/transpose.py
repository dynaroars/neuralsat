from beartype import beartype
import torch
from ....abstraction.operators import Affine
from ....abstraction.operators.batch import Samplewise
from ..context import Context
from ..registry import register


@beartype
class Transpose(torch.nn.Module):
    # Permute all model tensor axes according to the ONNX permutation.
    def __init__(self, axes: tuple[int, ...] | None):
        # Preserve an explicit permutation or the ONNX default reversed axis order.
        super().__init__()
        self.axes = axes

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        # Apply the declared permutation after checking that every axis occurs exactly once.
        axes = tuple(reversed(range(value.ndim))) if self.axes is None else self.axes
        if sorted(axes) != list(range(value.ndim)):
            raise ValueError('Transpose requires a permutation of all input axes.')
        return value.permute(axes)


@register('Transpose', (1, 13, 21, 23, 24, 25))
@beartype
def transpose(context: Context) -> None:
    # Fold constant permutations or register the same affine transformation for symbolic tensors.
    context.attributes_only('perm')
    axes = context.attributes.get('perm')
    module = Transpose(None if axes is None else tuple(axes))
    name = context.input(0)
    if name in context.builder.constants:
        context.builder.constant(context.node.output[0], module(context.constant(0)))
        return
    context.builder.emit(tuple(context.node.output), (name,), module, (Affine(Samplewise(module), Samplewise(module)),))
