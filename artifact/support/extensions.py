from beartype import beartype
import torch
from neuralsat.abstraction import Bounds
from neuralsat.abstraction.operators import Operator
from neuralsat.abstraction.operators.conversion import register as torch_handler
from neuralsat.model.onnx import register as onnx_handler
from neuralsat.model.onnx.context import Context


@beartype
class Difference(Operator):
    # Provide an abstract subtraction operator registered only by the extension test.
    def interval(self, left: Bounds, right: Bounds) -> Bounds:
        # Compute interval endpoints for the test operator.
        return Bounds(left.lower-right.upper, left.upper-right.lower)

    def backward(self, wedge, inputs, slope):
        # Propagate the test operator's affine coefficients and intercept.
        return (wedge, -wedge), wedge.new_zeros(wedge.shape[:2])


@beartype
class DifferenceLayer(torch.nn.Module):
    # Provide a concrete subtraction layer for testing operator registration.
    def forward(self, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        # Evaluate the concrete test model on its supplied input tensors.
        return left-right


@torch_handler(DifferenceLayer)
def difference_layer(module):
    # Register the example PyTorch subtraction layer with the abstract operator adapter.
    return Difference()


@onnx_handler('Difference', (1,), domain='artifact.extension')
@beartype
def difference(context: Context) -> None:
    # Translate the example subtraction operation through the extension registry.
    context.builder.emit(tuple(context.node.output), tuple(context.node.input), DifferenceLayer(), (Difference(),))
