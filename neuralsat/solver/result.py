from dataclasses import dataclass
from beartype import beartype
import torch


@beartype
@dataclass(frozen=True)
class OptimizationResult:
    # Report the retained upper bound, termination reason, elapsed time, and split count.
    upperbound: torch.Tensor
    reason: str
    elapsed: float
    splits: int


@beartype
@dataclass(frozen=True)
class VerificationResult:
    # Retain feasibility status, a validated assignment, and the bound over the remaining case cover.
    status: str
    reason: str
    assignment: dict[str, torch.Tensor] | None
    lowerbound: torch.Tensor
    elapsed: float
    splits: int
