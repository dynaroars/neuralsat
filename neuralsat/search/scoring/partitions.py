from beartype import beartype
import torch


@beartype
def distinct(table, selected, priority, *, separate_points=True):
    # Merge fan-out candidates by neuron, keeping distinct thresholds only for alternative partitions.
    coordinates = torch.stack((table.layers, table.coordinates), 1)
    if coordinates.unique(dim=0).shape[0] == coordinates.shape[0]:
        return priority
    rows = torch.arange(len(selected), device=priority.device)[:, None].expand_as(priority)
    columns = (rows, table.layers.expand_as(priority), table.coordinates.expand_as(priority))
    if separate_points:
        columns = (*columns, table.points[selected])
    identities = torch.stack(tuple(value.to(torch.float64) for value in columns), -1).reshape(-1, len(columns))
    _, groups = identities.unique(dim=0, return_inverse=True)
    indices = torch.arange(priority.numel(), device=priority.device)
    values = priority.flatten()
    best = priority.new_full((priority.numel(),), -torch.inf)
    best.scatter_reduce_(0, groups, values, reduce='amax', include_self=True)
    winning = indices if separate_points else torch.where(values == best[groups], indices, priority.numel())
    representatives = torch.full_like(indices, priority.numel())
    representatives.scatter_reduce_(0, groups, winning, reduce='amin', include_self=True)
    occupied = representatives < priority.numel()
    result = torch.full_like(best, -torch.inf)
    result[representatives[occupied]] = best[occupied]
    return result.reshape_as(priority)


@beartype
def ordered(table, selected, locations, scores, count, *, separate_points=True):
    # Fill unused probe slots with distinct unstable coordinates in deterministic score order.
    source = table.scores[0][selected]
    fallback = source.argsort(dim=1, descending=True, stable=True)
    priority = source.new_full(source.shape, -torch.inf)
    fallback_priority = torch.arange(source.shape[1], 0, -1, device=source.device, dtype=source.dtype)
    priority.scatter_(1, fallback, fallback_priority.expand_as(source))
    priority.masked_fill_(~torch.isfinite(source), -torch.inf)
    probe_priority = torch.arange(locations.shape[1], 0, -1, device=source.device, dtype=source.dtype)
    probe_priority = (probe_priority+source.shape[1]).expand_as(scores).masked_fill(~torch.isfinite(scores), -torch.inf)
    priority.scatter_reduce_(1, locations, probe_priority, reduce='amax', include_self=True)
    priority = distinct(table, selected, priority, separate_points=separate_points)
    values, choices = priority.topk(count, dim=1)
    return choices.masked_fill(~torch.isfinite(values), -1)
