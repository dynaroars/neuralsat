from math import prod
from beartype import beartype
import torch


@beartype
class FeatureMap:
    # Map logical source coordinates to a fixed compact parameter axis with explicit absent-coordinate sentinels.
    def __init__(self, indices: torch.Tensor, shape: tuple[int, ...], batch: int):
        # Build immutable lookup metadata once from the initially unstable source-feature union.
        self.indices, self.shape = indices, shape
        self.lookup = torch.full((prod(shape),), -1, device=indices.device, dtype=torch.long)
        self.lookup[indices] = torch.arange(indices.numel(), device=indices.device)
        self.batches = torch.arange(batch, device=indices.device)
        self.offsets = torch.zeros(batch, device=indices.device, dtype=torch.long)
