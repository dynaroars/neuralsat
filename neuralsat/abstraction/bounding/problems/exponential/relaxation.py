from dataclasses import dataclass
import torch
from beartype import beartype
from .....settings import Settings
from .expression import ExpPolynomial
from .hermite import enclosure
from .bernstein import coefficients, grid, initial_parameters, square_coefficients


@beartype
@dataclass(frozen=True)
class Relaxation:
    # Retain fused polynomial envelopes and their interval and affine bound calculations.
    coefficients: torch.Tensor
    errors: torch.Tensor
    nodes: torch.Tensor
    middle: torch.Tensor
    radius: torch.Tensor
    mask: torch.Tensor
    scale: torch.Tensor
    initial: torch.Tensor
    settings: Settings

    @classmethod
    def build(cls, expression: ExpPolynomial, lower: torch.Tensor, upper: torch.Tensor,
              basis: torch.Tensor, scale: torch.Tensor, settings: Settings) -> 'Relaxation':
        # Construct a fused relaxation from its expression and input interval.
        dimension = lower.shape[-1]
        middle = (lower+upper)/2
        radius = ((upper-lower)/2).clamp(min=settings.fused_radius_floor)
        center = middle@basis
        transform = basis.T[None]*radius[:, None, :]
        low, high = enclosure(expression, center, transform, settings)
        normalization = scale.reshape(-1, 1, *((1,)*dimension))
        signed = torch.cat((low/normalization, -high/normalization), 1)
        values, errors = coefficients(signed, dimension, settings)
        if not torch.isfinite(values).all():
            raise FloatingPointError('Nonfinite Bernstein branch enclosure.')
        mask = (radius > settings.fused_active_radius).to(lower.dtype)
        initial = initial_parameters(signed, dimension, mask)
        nodes = grid(signed.shape[-1]-1, dimension, lower.device, lower.dtype)
        return cls(values, errors, nodes, middle, radius, mask, scale, initial, settings)

    def planes(self, parameters: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # Construct lower and upper affine planes over the supplied input interval.
        dimension = self.middle.shape[-1]
        slopes = parameters[..., :dimension]*self.mask[:, None, None]
        factors = parameters[..., dimension:dimension+dimension*dimension].reshape(*parameters.shape[:-1], dimension, dimension)
        shifts = parameters[..., dimension+dimension*dimension:]
        square = square_coefficients(factors, shifts, self.nodes, 6)
        residual = self.coefficients[:, None]-square-slopes@self.nodes.T
        rounding = self.settings.fused_bernstein_roundoff*torch.finfo(residual.dtype).eps*(
            1+self.coefficients[:, None].abs().amax(-1)+square.abs().amax(-1)+slopes.abs().sum(-1))
        lowest = residual.amin(-1)-self.errors[:, None]-rounding
        rows = slopes/self.radius[:, None, None]
        bias = lowest-(rows*self.middle[:, None, None]).sum(-1)
        rows, bias = rows*self.scale[:, None, None, None], bias*self.scale[:, None, None]
        lower, upper = rows.chunk(2, dim=2)
        low_bias, high_bias = bias.chunk(2, dim=2)
        return lower, low_bias, -upper, -high_bias

    def interval(self) -> tuple[torch.Tensor, torch.Tensor]:
        # Bound the fused expression over its normalized input box.
        signed = (self.coefficients.amin(-1)-self.errors)*self.scale[:, None]
        low, negative_high = signed.chunk(2, dim=-1)
        return low, -negative_high
