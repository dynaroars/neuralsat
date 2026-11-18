from beartype import beartype
import torch
from ..arithmetic.affine import ElementwiseAffine
from ...bounding.intervals.bounds import Bounds


@beartype
class BatchNorm(ElementwiseAffine):
    # Represent evaluation-mode normalization as a fixed affine transformation.
    def __init__(self, module: torch.nn.BatchNorm1d | torch.nn.BatchNorm2d) -> None:
        # Freeze normalization parameters and validate the use of fixed running statistics.
        if module.training or not module.track_running_stats:
            raise ValueError('BatchNorm requires fixed evaluation statistics.')
        weight = torch.ones_like(module.running_mean) if module.weight is None else module.weight.detach()
        bias = torch.zeros_like(weight) if module.bias is None else module.bias.detach()
        self.branch_bias_value = bias.detach().clone()
        scale = weight/(module.running_var+module.eps).sqrt()
        super().__init__(scale, bias-module.running_mean*scale)

    def interval(self, value: Bounds) -> Bounds:
        # Enclose fixed-statistics normalization over the supplied input intervals.
        return self.__operator(value).interval(value)

    def backward(self, wedge: torch.Tensor, inputs: tuple[Bounds, ...],
                 slope: torch.Tensor | None) -> tuple[tuple[torch.Tensor | None, ...], torch.Tensor]:
        # Propagate objective coefficients through fixed-statistics normalization and accumulate the affine intercept.
        return self.__operator(inputs[0]).backward(wedge, inputs, slope)

    def __operator(self, value: Bounds) -> ElementwiseAffine:
        # Construct the fixed affine normalization map from the stored statistics.
        shape = (1, -1, *((1,)*(value.lower.ndim-2)))
        return ElementwiseAffine(self.weight.reshape(shape), self.bias.reshape(shape))
