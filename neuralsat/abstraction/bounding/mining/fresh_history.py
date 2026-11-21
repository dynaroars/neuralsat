from beartype import beartype
import torch
from ..intervals.bounds import Bounds
from .history import parameters


@beartype
def rebuild(pool, root, source):
    # Rebuild original input boxes and graph intervals using only the current explicit phase history.
    keep = source.cache.tensors['split', 'sign'] != 0
    trial = parameters(root, source, keep)
    identities = trial.tensors['objective',]
    for name, interval in pool.inputs.items():
        trial.tensors['input_lower', name] = interval.lower.index_select(0, identities)
        trial.tensors['input_upper', name] = interval.upper.index_select(0, identities)
    templates = {key[1]: value for key, value in root.cache.tensors.items() if key[0] == 'certified'}
    trial.tensors = {key: value for key, value in trial.tensors.items()
                     if key[:1] != ('cache',) or key[1] not in ('lower', 'upper', 'certified', 'infeasible', 'refined', 'mining', 'clip_cover')}
    cache = trial.cache
    tensors = {key[1]: value for key, value in cache.tensors.items() if key[0] == 'split'}
    lookup = {name: index for index, name in enumerate(pool.names)}
    empty = torch.zeros(len(trial), device=identities.device, dtype=torch.bool)
    values = {}
    for name, interval in trial.inputs.items():
        values[name], crossed = __restrict(name, interval, tensors, lookup)
        empty |= crossed
    for node in pool.graph.nodes:
        interval = node.operator.interval(*(values[parent] for parent in node.parents))
        values[node.name], crossed = __restrict(node.name, interval, tensors, lookup)
        empty |= crossed
    cache.retain_intervals(values)
    cache.tensors['infeasible',] = torch.zeros_like(empty)
    cache.tensors['refined',] = torch.ones_like(empty)
    trial.retain(cache)
    return trial, templates, empty


@beartype
def __restrict(name, interval, tensors, lookup):
    # Mark only finite strictly contradictory phase intersections and keep arithmetic endpoints valid.
    lower, upper = interval.lower.unsqueeze(-1).flatten(1), interval.upper.unsqueeze(-1).flatten(1)
    empty = torch.zeros(lower.shape[0], device=lower.device, dtype=torch.bool)
    if name not in lookup:
        return interval, empty
    selected = (tensors['node'] == lookup[name]) & (tensors['sign'] != 0)
    coordinate = torch.where(selected, tensors['coordinate'], 0)
    if bool(((coordinate < 0) | (coordinate >= lower.shape[1])).any()):
        raise ValueError('Retained phase coordinates must lie within their graph node.')
    lo, hi = lower.clone(), upper.clone()
    lo.scatter_reduce_(1, coordinate, torch.where(selected & (tensors['sign'] < 0), tensors['point'].to(lo), -torch.inf), reduce='amax')
    hi.scatter_reduce_(1, coordinate, torch.where(selected & (tensors['sign'] > 0), tensors['point'].to(hi), torch.inf), reduce='amin')
    finite = torch.isfinite(lo) & torch.isfinite(hi)
    crossed = finite & (lo > hi)
    empty = crossed.any(1)
    valid = finite & (lo <= hi)
    return Bounds(torch.where(valid, lo, lower).reshape_as(interval.lower),
                  torch.where(valid, hi, upper).reshape_as(interval.upper)), empty
