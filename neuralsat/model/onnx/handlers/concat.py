from beartype import beartype
import torch
from ....abstraction.operators import Affine
from ....abstraction.operators.batch import Samplewise
from ..context import Context
from ..registry import register


@beartype
class Concatenation(torch.nn.Module):
    # Execute ONNX concatenation along its declared axis.
    def __init__(self, axis: int):
        # Store the ONNX concatenation axis.
        super().__init__()
        self.axis = axis

    def forward(self, *values: torch.Tensor) -> torch.Tensor:
        # Join concrete ONNX inputs along the declared axis.
        return torch.cat(values, self.axis)


@register('Concat', (4, 11, 13))
@beartype
def concat(context: Context) -> None:
    # Import concatenation with its declared tensor axis.
    context.attributes_only('axis')
    module = Concatenation(context.attributes['axis'])
    context.builder.emit(tuple(context.node.output), tuple(context.node.input), module, (Affine(Samplewise(module)),))
