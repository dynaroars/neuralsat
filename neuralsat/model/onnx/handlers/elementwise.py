from beartype import beartype
import torch
from ....abstraction.operators import Affine, ReLU, Sigmoid, Sum
from ..context import Context
from ..registry import register


@register('Relu', (6, 13, 14))
@beartype
def relu(context: Context) -> None:
    # Adapt a ReLU operation to the shared bound representation.
    context.attributes_only()
    context.builder.emit(tuple(context.node.output), (context.input(0),), torch.nn.ReLU(), (ReLU(),))


@register('Identity', (1, 13, 14, 16, 19, 21, 23, 24, 25))
@beartype
def identity(context: Context) -> None:
    # Import an identity operation without changing its input value.
    context.attributes_only()
    module = torch.nn.Identity()
    context.builder.emit(tuple(context.node.output), (context.input(0),), module, (Affine(module),))


@beartype
class Addition(torch.nn.Module):
    # Execute ONNX elementwise addition with PyTorch broadcasting semantics.
    def forward(self, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        # Add the two concrete tensors using elementwise broadcasting.
        return left+right


@register('Add', (7, 13, 14))
@beartype
def add(context: Context) -> None:
    # Add the supplied values under the enclosing object's validation contract.
    context.attributes_only()
    context.builder.emit(tuple(context.node.output), (context.input(0), context.input(1)), Addition(), (Sum(),))


@register('Sigmoid', (6, 13))
@beartype
def sigmoid(context: Context) -> None:
    # Adapt a sigmoid operation to the shared unary relaxation.
    context.attributes_only()
    context.builder.emit(tuple(context.node.output), (context.input(0),), torch.nn.Sigmoid(), (Sigmoid(),))
