from beartype import beartype
import torch


@beartype
def split(value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # Split coefficient signs with a single positive-branch derivative at zero.
    positive = value >= 0
    return torch.where(positive, value, 0.), torch.where(positive, 0., value)
