from ...representation.wedges.sparse import SparseWedge
from beartype import beartype
import torch
import torch.nn.functional as functional
from ..base import Operator
from ...bounding.intervals.bounds import Bounds
from ...bounding.intervals.support import center_radius


@beartype
class Conv2d(Operator):
    # Propagate convolution bounds and input coefficients using the layer's stride and padding.
    def __init__(self, module: torch.nn.Conv2d) -> None:
        # Copy convolution parameters and geometry for interval and coefficient propagation.
        if module.padding_mode != 'zeros' or isinstance(module.padding, str):
            raise NotImplementedError('Convolution requires explicit zero padding.')
        self.weight = module.weight.detach().clone()
        self.bias = None if module.bias is None else module.bias.detach().clone()
        self.stride, self.padding = module.stride, module.padding
        self.dilation, self.groups = module.dilation, module.groups

    def __convolve(self, value, weight, bias=None):
        # Apply the configured convolution with the supplied weight tensor.
        return functional.conv2d(value, weight, bias, self.stride, self.padding, self.dilation, self.groups)

    def interval(self, value: Bounds) -> Bounds:
        # Enclose convolution with two midpoint-radius convolutions instead of four signed endpoint convolutions.
        midpoint, radius = center_radius(value.lower, value.upper)
        center = self.__convolve(midpoint, self.weight, self.bias)
        deviation = self.__convolve(radius, self.weight.abs())
        return Bounds(center-deviation, center+deviation)

    def backward(self, wedge: torch.Tensor, inputs: tuple[Bounds, ...], slope: torch.Tensor | None) -> tuple[tuple[torch.Tensor | None, ...], torch.Tensor]:
        # Propagate objective coefficients through convolution and accumulate the affine intercept.
        batch, rows = wedge.shape[:2]
        shape = (batch * rows, *inputs[0].lower.shape[1:])
        result = torch.nn.grad.conv2d_input(shape, self.weight, wedge.flatten(0, 1),
                                            self.stride, self.padding, self.dilation, self.groups)
        bias = torch.zeros_like(self.weight[:, 0, 0, 0]) if self.bias is None else self.bias
        intercept = (wedge * bias[None, None, :, None, None]).unsqueeze(-1).flatten(2).sum(-1)
        return (result.reshape(batch, rows, *shape[1:]),), intercept

    def sparse_backward(self, wedge: SparseWedge, inputs: tuple[Bounds, ...], slope: torch.Tensor | None) -> tuple[tuple[torch.Tensor | SparseWedge | None, ...], torch.Tensor]:
        # Propagate sparse output coefficients using the operator's supported sparse rule.
        result, bias = wedge.convolution(self, inputs[0])
        return (result,), bias
