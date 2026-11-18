from dataclasses import dataclass
from beartype import beartype
import torch
from .geometry import paired_map


@beartype
@dataclass(frozen=True)
class Objective:
    # Combine a minimum of affine objectives with nonnegative affine feasibility constraints.
    source: torch.Tensor
    destination: torch.Tensor
    source_bias: torch.Tensor
    destination_bias: torch.Tensor
    source_start: torch.Tensor
    destination_start: torch.Tensor

    def to(self, dtype: torch.dtype):
        # Convert objective coefficients and initial class multipliers to the quadratic working precision.
        return Objective(*(value.to(dtype=dtype) for value in
                           (self.source, self.destination, self.source_bias, self.destination_bias,
                            self.source_start, self.destination_start)))

    def terms(self, source: torch.Tensor, destination: torch.Tensor, geometry, reference: torch.Tensor):
        # Form one class-constrained affine objective in normalized mean and difference coordinates.
        left = torch.einsum('qk,qkn->qn', source, self.source)/reference[:, None]
        right = torch.einsum('qk,qkn->qn', destination, self.destination)/reference[:, None]
        a, _ = paired_map(left, geometry.radius, geometry.distance)
        _, b = paired_map(right, geometry.radius, geometry.distance)
        middle = torch.cat(geometry.middle)
        constant = ((source*self.source_bias).sum(-1)+(destination*self.destination_bias).sum(-1))/reference
        constant = constant + (left+right) @ middle
        widths = [2*value.numel() for value in geometry.radius]
        return list((a+b).split(widths, -1)), constant
