from dataclasses import dataclass
from beartype import beartype
import torch


@beartype
@dataclass(frozen=True)
class OptimizationSearchResult:
    # Return the bound over the retained domain cover and the branch-and-bound stopping reason.
    upperbound: torch.Tensor
    reason: str
    splits: int


@beartype
@dataclass(frozen=True)
class VerificationSearchResult:
    # Return a case's search status, retained bound, optional witness, and consumed split count.
    status: str
    reason: str
    assignment: dict[str, torch.Tensor] | None
    lowerbound: torch.Tensor
    splits: int
