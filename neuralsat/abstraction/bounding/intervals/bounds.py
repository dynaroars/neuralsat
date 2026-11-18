from beartype import beartype
from dataclasses import dataclass
import torch
from .support import minimum as box_minimum


@beartype
@dataclass(frozen=True)
class Bounds:
    # Store interval endpoints with a leading verification-batch axis.
    lower: torch.Tensor
    upper: torch.Tensor

    def __post_init__(self) -> None:
        # Require finite, ordered endpoints with matching batch shapes, devices, and dtypes.
        self.__validate_structure()
        if not torch.isfinite(self.lower).all() or not torch.isfinite(self.upper).all():
            raise ValueError('Bounds must be finite.')
        if (self.lower > self.upper).any():
            raise ValueError('Lower bounds exceed upper bounds.')

    @classmethod
    def from_validated(cls, lower: torch.Tensor, upper: torch.Tensor) -> 'Bounds':
        # Reuse already validated endpoint views or copies without repeating device-value checks.
        result = object.__new__(cls)
        object.__setattr__(result, 'lower', lower)
        object.__setattr__(result, 'upper', upper)
        result.__validate_structure()
        return result

    def __validate_structure(self) -> None:
        # Check endpoint metadata without reading tensor values or synchronizing their device.
        if self.lower.shape != self.upper.shape or self.lower.ndim < 1 or self.lower.shape[0] == 0:
            raise ValueError('Bounds require matching (batch, *features) tensors.')
        if self.lower.device != self.upper.device or self.lower.dtype != self.upper.dtype:
            raise ValueError('Bounds must share device and dtype.')

    def minimum(self, wedge: torch.Tensor) -> torch.Tensor:
        # Minimize affine coefficients with the midpoint subgradient when a coefficient is zero.
        return box_minimum(wedge, self.lower, self.upper)

    def select(self, indices: torch.Tensor) -> 'Bounds':
        # Select input intervals in the requested subproblem order.
        return Bounds.from_validated(self.lower.index_select(0, indices), self.upper.index_select(0, indices))
