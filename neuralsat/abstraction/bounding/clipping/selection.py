from beartype import beartype
import torch


@beartype
def coordinates(name, reference, cache, settings):
    # Rank unstable coordinates by relaxation gap and negative mean objective sensitivity.
    lower = reference.lower.reshape(reference.lower.shape[0], -1)
    upper = reference.upper.reshape_as(lower)
    negative, positive = (-lower).clamp(min=0), upper.clamp(min=0)
    width = (upper-lower).clamp(min=torch.finfo(lower.dtype).tiny)
    score = negative*(positive/width)
    coefficients = [value.reshape(value.shape[0], value.shape[1], -1).mean(1)
                    for key, value in cache.tensors.items()
                    if key[0] == 'wedge' and key[-1] == name
                    and value[0, 0].numel() == lower.shape[1]]
    if coefficients:
        sensitivity = (-torch.stack(coefficients).mean(0)).clamp(min=0)
        score *= sensitivity
    count = min(settings.clipping_topk, lower.shape[1])
    positions = score.topk(count, dim=1).indices
    active = ((lower < 0) & (upper > 0)).gather(1, positions)
    return positions, active
