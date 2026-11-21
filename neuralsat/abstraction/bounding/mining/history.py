from beartype import beartype
import torch
from ....settings import DEFAULTS
from ...constraints.affine.support import used


@beartype
def influence(batch, lower, previous, bonus=DEFAULTS.conflict_score_bonus):
    # Attribute bound improvement to every new split since the preceding batched bound pass.
    cache = batch.cache
    if ('split', 'score') not in cache.tensors:
        return
    scores = cache.tensors['split', 'score']
    gain = lower-previous
    gain = torch.where(torch.isfinite(gain), gain.clamp(min=0), 0.)
    fresh = (scores == 0) & (cache.tensors['split', 'sign'] != 0)
    scores.copy_(torch.where(fresh, gain[:, None]+bonus, scores))


@beartype
def retained(cache, quantile):
    # Retain influential decisions and decisions with positive optimized split multipliers.
    sign = cache.tensors['split', 'sign']
    occupied = sign != 0
    scores = cache.tensors.get(('split', 'score'), torch.zeros_like(sign))
    ranked = torch.where(occupied, scores, torch.nan)
    threshold = torch.nanquantile(ranked, quantile, dim=1, keepdim=True, interpolation='midpoint')
    return (occupied & (scores >= threshold)) | multipliers(cache)


@beartype
def multipliers(cache, objectives=None):
    # Retain each phase used by any mapped preactivation or postactivation proof multiplier.
    return used(cache, objectives)


@beartype
def parameters(root, source, keep):
    # Copy optimization parameters and selected split metadata without inheriting child intervals.
    cache = root.cache
    for key, value in source.cache.tensors.items():
        if key[0] in ('split', 'slope', 'slope_present', 'beta', 'optimized') or (key[0] == 'mining' and key[2] == 'search_generation'):
            cache.tensors[key] = value.clone()
    cache.tensors['split', 'sign'] *= keep
    sign = cache.tensors['split', 'sign']
    cache.tensors['infeasible',] = torch.zeros(len(root), device=sign.device, dtype=torch.bool)
    root.retain(cache)
    return root


@beartype
def restore(root, source, keep, names):
    # Restore root intervals and tighten only the retained phase decisions.
    root = parameters(root, source, keep)
    cache = root.cache
    sign, nodes, positions, points = (cache.tensors['split', name] for name in ('sign', 'node', 'coordinate', 'point'))
    for identifier, name in enumerate(names):
        lower, upper = cache.tensors['lower', name].unsqueeze(-1).flatten(1), cache.tensors['upper', name].unsqueeze(-1).flatten(1)
        active = (nodes == identifier) & keep
        index = torch.where(active, positions, 0)
        lower.scatter_reduce_(1, index, torch.where(active & (sign < 0), points.to(lower), -torch.inf), reduce='amax')
        upper.scatter_reduce_(1, index, torch.where(active & (sign > 0), points.to(upper), torch.inf), reduce='amin')
    root.retain(cache)
    return root
