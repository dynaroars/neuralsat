from dataclasses import dataclass
from beartype import beartype
import torch
from ..domains.batch import DomainBatch


@beartype
@dataclass
class BranchResult:
    # Return child domains, the parent selection mask, and whether their bounds are already evaluated.
    children: DomainBatch
    branched: torch.Tensor
    evaluated: bool = False
