from dataclasses import dataclass
from beartype import beartype
import torch
from .base import Constraint


@beartype
def weights(multiplier: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
    # Remove padded and redundant self-predicate multipliers from each distinguished objective row.
    rows = multiplier.shape[1]
    diagonal = torch.eye(rows, multiplier.shape[2], device=multiplier.device, dtype=torch.bool)
    return multiplier.clamp(min=0)*active[:, None]*(~diagonal)[None]


@beartype
@dataclass(frozen=True)
class PredicateConstraint(Constraint):
    # Combine distinct active predicate residuals without reweighting a row by its own multiplier.
    active: torch.Tensor

    def terms(self, multiplier: torch.Tensor) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        # Apply exactly the same effective predicate weights used by the normalized margin score.
        return super().terms(weights(multiplier, self.active))
