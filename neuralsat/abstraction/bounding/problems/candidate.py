from dataclasses import dataclass
from beartype import beartype
import torch


@beartype
@dataclass(frozen=True)
class CandidateResult:
    # Carry a candidate upper bound and explicit warm data for the next registered tightening stage.
    upper: torch.Tensor
    state: object = None
