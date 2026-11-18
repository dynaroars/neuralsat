from beartype import beartype
import torch


@beartype
def normalize(weights: torch.Tensor) -> torch.Tensor:
    # Normalize nonnegative weights into a simplex distribution.
    positive = weights.clamp(min=0)
    total = positive.sum(-1, keepdim=True)
    return torch.where(total > 0, positive / total.clamp(min=torch.finfo(weights.dtype).tiny),
                       torch.full_like(weights, 1 / weights.shape[-1]))


@beartype
def project(weights: torch.Tensor) -> None:
    # Project candidate weights onto the nonnegative unit-sum simplex.
    ordered = weights.sort(dim=-1, descending=True).values
    rank = torch.arange(1, weights.shape[-1] + 1, device=weights.device, dtype=weights.dtype)
    offsets = (ordered.cumsum(-1) - 1) / rank
    count = (ordered > offsets).sum(-1, keepdim=True).clamp(min=1)
    cutoff = offsets.gather(-1, count - 1)
    weights.copy_((weights - cutoff).clamp(min=0))
