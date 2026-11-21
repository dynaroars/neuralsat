from beartype import beartype
import torch


@beartype
def advance(cache, depth, settings):
    # Count actual descendant bounding rounds without counting root bounds or branch probes.
    if settings.clipping != 'disabled' and bool((depth > 0).any()):
        cache.resources['clipping_round'] = cache.resources.get('clipping_round', 0)+1


@beartype
def history(tensors, cache, settings):
    # Retain recent occupied split slots after the initial full-history clipping rounds.
    count = settings.clipping_history_rows
    sign = tensors['sign']
    if count is None or sign.shape[1] <= count or cache.resources.get('clipping_round', 0) <= settings.clipping_full_history_rounds:
        return tensors
    slots = torch.arange(sign.shape[1], device=sign.device).expand_as(sign)
    ranked = torch.where(sign != 0, slots, -1)
    selected = ranked.topk(count, dim=1).indices
    selected = selected.sort(dim=1).values
    return {name: value.gather(1, selected) for name, value in tensors.items()}
