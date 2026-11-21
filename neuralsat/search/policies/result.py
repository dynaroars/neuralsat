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
    splits: int | None = None

    @property
    def count(self):
        # Count committed internal partitions when one policy expands several complete split levels.
        return int(self.branched.sum()) if self.splits is None else self.splits
