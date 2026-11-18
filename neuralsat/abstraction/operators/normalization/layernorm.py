from ...bounding.propagation.signs import split
from beartype import beartype
import torch
from ..base import Operator
from ...bounding.intervals.bounds import Bounds
from .bounds import layernorm_intervals
from .planes import layernorm_planes


@beartype
class LayerNorm(Operator):
    # Relax feature normalization using coupled intermediate bounds and affine planes.
    def __init__(self, module: torch.nn.LayerNorm):
        # Retain the feature shape, affine parameters, and normalization epsilon.
        if len(module.normalized_shape) != 1:
            raise NotImplementedError('CLAD fused LayerNorm currently supports the last axis only.')
        self.epsilon = module.eps
        self.weight = 1 if module.weight is None else module.weight.detach().clone()
        self.bias = 0 if module.bias is None else module.bias.detach().clone()

    def interval(self, value: Bounds) -> Bounds:
        # Enclose feature normalization over the supplied input intervals.
        *_, lower, upper = layernorm_intervals(value.lower, value.upper, self.epsilon)
        left, right = lower*self.weight, upper*self.weight
        return Bounds(torch.minimum(left, right)+self.bias, torch.maximum(left, right)+self.bias)

    def refinement_inputs(self, parents: tuple[str, ...]) -> tuple[str, ...]:
        # Identify parent nodes whose intervals should be tightened before relaxing this operator.
        return parents

    def backward(self, wedge: torch.Tensor, inputs: tuple[Bounds, ...], slope: torch.Tensor | None) -> tuple[tuple[torch.Tensor | None, ...], torch.Tensor]:
        # Propagate objective coefficients through feature normalization and accumulate the affine intercept.
        lk, lb, uk, ub = layernorm_planes(inputs[0].lower, inputs[0].upper, self.epsilon)
        scaled = wedge*self.weight
        positive, negative = split(scaled)
        result = torch.matmul(positive.unsqueeze(-2), lk[:, None]).squeeze(-2)
        result = result+torch.matmul(negative.unsqueeze(-2), uk[:, None]).squeeze(-2)
        intercept = (positive*lb[:, None]+negative*ub[:, None]+wedge*self.bias).unsqueeze(-1).flatten(2).sum(-1)
        return (result,), intercept
