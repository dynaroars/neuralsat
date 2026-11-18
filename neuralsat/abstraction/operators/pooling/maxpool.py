from ...bounding.propagation.signs import split
from beartype import beartype
import torch
import torch.nn.functional as functional
from torch.nn.modules.utils import _pair
from ..base import Operator
from ...bounding.intervals.bounds import Bounds
from ....settings import DEFAULTS


@beartype
class MaxPool(Operator):
    # Bound maxima over pooling windows with optimized affine weights.
    def __init__(self, module: torch.nn.MaxPool2d):
        # Retain the pooling window, stride, padding, dilation, and ceil-mode configuration.
        self.kernel = _pair(module.kernel_size)
        self.stride = _pair(module.stride or module.kernel_size)
        self.padding, self.dilation = _pair(module.padding), _pair(module.dilation)
        self.ceil = module.ceil_mode

    def __pool(self, value):
        # Apply the configured maximum-pooling window and padding convention.
        return functional.max_pool2d(value, self.kernel, self.stride, self.padding, self.dilation, self.ceil, True)

    def interval(self, value: Bounds) -> Bounds:
        # Enclose maximum pooling over the supplied input intervals.
        return Bounds(self.__pool(value.lower)[0], self.__pool(value.upper)[0])

    def refinement_inputs(self, parents: tuple[str, ...]) -> tuple[str, ...]:
        # Identify parent nodes whose intervals should be tightened before relaxing this operator.
        return parents

    def initialize_slope(self, inputs: tuple[Bounds, ...], rows: int) -> torch.Tensor | None:
        # Allocate the operator's relaxation parameters for every subproblem and objective row.
        shape = self.interval(inputs[0]).lower.shape
        return inputs[0].lower.new_full((shape[0], rows, *shape[1:]), DEFAULTS.maxpool_slope_initial)

    def backward(self, wedge: torch.Tensor, inputs: tuple[Bounds, ...], slope: torch.Tensor | None) -> tuple[tuple[torch.Tensor | None, ...], torch.Tensor]:
        # Propagate objective coefficients through maximum pooling and accumulate the affine intercept.
        value = inputs[0]
        batch, channels, height, width = value.lower.shape
        _, selected = self.__pool((value.lower+value.upper)/2)
        upper, maximum = self.__pool(value.upper)
        offset = torch.arange(channels, device=wedge.device)[None, :, None, None]*height*width
        selected, maximum = (selected+offset).unsqueeze(-1).flatten(1), (maximum+offset).unsqueeze(-1).flatten(1)
        lstar = value.lower.unsqueeze(-1).flatten(1).gather(1, maximum)
        lmax = self.__pool(value.lower)[0].unsqueeze(-1).flatten(1)
        oh, ow = upper.shape[-2:]
        bottom = max(self.padding[0], (oh-1)*self.stride[0]+(self.kernel[0]-1)*self.dilation[0]+1-height-self.padding[0])
        right = max(self.padding[1], (ow-1)*self.stride[1]+(self.kernel[1]-1)*self.dilation[1]+1-width-self.padding[1])
        padded = functional.pad(value.upper, (self.padding[1], right, self.padding[0], bottom), value=-torch.inf)
        patches = functional.unfold(padded, self.kernel, dilation=self.dilation, stride=self.stride).reshape(batch, channels, -1, oh*ow)
        dummy = patches.new_full((batch, channels, 1, oh*ow), -torch.inf)
        second = torch.cat((patches, dummy), 2).topk(2, dim=2).values[:, :, 1].unsqueeze(-1).flatten(1)
        threshold = torch.maximum(lmax, second)[:, None]
        top, low = upper.unsqueeze(-1).flatten(1)[:, None], lstar[:, None]
        mixture = DEFAULTS.maxpool_slope_initial if slope is None else slope.unsqueeze(-1).flatten(2).clamp(0, 1)
        threshold = threshold+mixture*(top-threshold)
        denominator = top-low
        slope = torch.where(denominator > 0, (top-threshold)/torch.where(denominator > 0, denominator, 1.), 0.).clamp(0, 1)
        intercept = threshold-slope*low
        weight = wedge.unsqueeze(-1).flatten(2)
        result = weight.new_zeros(batch, weight.shape[1], channels*height*width)
        positive, negative = split(weight)
        result = result.scatter_add(2, selected[:, None].expand_as(weight), positive)
        result = result.scatter_add(2, maximum[:, None].expand_as(weight), negative*slope)
        return (result.reshape(batch, weight.shape[1], channels, height, width),), (negative*intercept).sum(-1)
