from beartype import beartype
import torch
from ....abstraction.operators.linear.matrix import MatrixAffine
from ..context import Context
from ..registry import register


@beartype
class Gemm(torch.nn.Module):
    # Execute ONNX matrix multiplication with declared scaling and transpose attributes.
    def __init__(self, weight: torch.Tensor, bias: torch.Tensor, transposed: bool):
        # Store the imported matrix, bias, and input-transposition flag.
        super().__init__()
        self.register_buffer('weight', weight)
        self.register_buffer('bias', bias)
        self.axes = {False: (0, 1), True: (1, 0)}[transposed]

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        # Apply the imported transpose convention and fixed affine map.
        return value.permute(self.axes)@self.weight+self.bias


@register('Gemm', (7, 9, 11, 13))
@beartype
def gemm(context: Context) -> None:
    # Import ONNX matrix multiplication with its transpose, scale, and bias attributes.
    context.attributes_only('alpha', 'beta', 'transA', 'transB')
    attributes = context.attributes
    axes = {0: (0, 1), 1: (1, 0)}[attributes.get('transB', 0)]
    weight = context.constant(1).permute(axes)*attributes.get('alpha', 1)
    bias = weight.new_zeros(())
    if len(context.node.input) > 2 and context.node.input[2]:
        bias = context.constant(2)*attributes.get('beta', 1)
    module = Gemm(weight, bias, bool(attributes.get('transA', 0)))
    operator = MatrixAffine(weight, bias, module.axes)
    context.builder.emit(tuple(context.node.output), (context.input(0),), module, (operator,))
