from beartype import beartype
import torch
from ..shape import Flatten
from ..conversion import register


@register(torch.nn.Flatten)
@beartype
def flatten(module: torch.nn.Flatten) -> Flatten:
    # Adapt a flatten operation while retaining its declared dimensions.
    if module.start_dim != 1 or module.end_dim != -1:
        raise NotImplementedError('Flatten must preserve the batch axis.')
    return Flatten()
