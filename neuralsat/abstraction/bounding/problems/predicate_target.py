from dataclasses import dataclass
from beartype import beartype
import torch


@beartype
@dataclass
class PredicateTarget:
    # Stop when every case has a violated asserted row and mask already discharged cases.
    rows: torch.Tensor
    strict: torch.Tensor
    baseline: torch.Tensor

    def excluded(self, lower: torch.Tensor) -> torch.Tensor:
        # Combine retained affine and interval certificates with each row's exact comparison direction.
        bound = torch.maximum(lower, self.baseline)
        return (((bound > 0) | ((bound >= 0) & self.strict)) & self.rows).any(1)

    def active(self, lower: torch.Tensor) -> torch.Tensor:
        # Optimize only valid objective rows belonging to cases that still need a certificate.
        return self.rows & ~self.excluded(lower)[:, None]

    def __call__(self, lower: torch.Tensor) -> bool:
        # Finish gradient iterations once the entire current batch is excluded.
        return bool(self.excluded(lower).all())
