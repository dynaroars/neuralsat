from beartype import beartype
import torch
from ....abstraction.operators import Affine
from ....abstraction.operators.batch import Samplewise
from ..context import Context
from ..registry import register
from .elementwise import Addition


@beartype
class Subtraction(torch.nn.Module):
    # Subtract two model tensors with ONNX multidirectional broadcasting.
    def forward(self, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        # Subtract corresponding broadcast coordinates.
        return left-right


@beartype
class Division(torch.nn.Module):
    # Divide a model tensor by a fixed nonzero denominator.
    def __init__(self, denominator: torch.Tensor):
        # Retain the imported denominator and reject undefined division.
        super().__init__()
        if not torch.isfinite(denominator).all() or (denominator == 0).any():
            raise ValueError('Affine division requires finite nonzero denominators.')
        self.register_buffer('denominator', denominator)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        # Divide each coordinate by the broadcast denominator.
        return value/self.denominator


@register('Sub', (7, 13, 14))
@beartype
def subtraction(context: Context) -> None:
    # Register broadcast subtraction with its exact absolute linear map.
    context.attributes_only()
    module = Subtraction()
    operator = Affine(Samplewise(module), Samplewise(Addition()))
    context.builder.emit(tuple(context.node.output), (context.input(0), context.input(1)), module, (operator,))


@register('Div', (7, 13, 14))
@beartype
def division(context: Context) -> None:
    # Register fixed-denominator division through the shared affine abstraction.
    context.attributes_only()
    denominator = context.constant(1)
    if not denominator.is_floating_point():
        raise NotImplementedError('Integer division requires truncated-integer semantics.')
    module = Division(denominator)
    operator = Affine(Samplewise(module), Samplewise(Division(denominator.abs())))
    context.builder.emit(tuple(context.node.output), (context.input(0),), module, (operator,))
