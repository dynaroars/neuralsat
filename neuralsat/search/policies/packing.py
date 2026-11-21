from math import floor, log2
from beartype import beartype
import torch
from ..scoring.filtering import rank
from ..scoring.partitions import ordered
from .activation import children


@beartype
def depth(batch, selected, task):
    # Fill small bound batches with complete activation partitions within the search limits.
    settings = task.settings
    minimum = 2*settings.search_batch_size*settings.branch_min_batch_ratio
    levels = max(1, floor(log2(max(1, minimum/len(batch)))))
    if levels == 1:
        return levels
    if settings.search_depth is not None:
        capacity = settings.search_depth-int(batch.tensors['depth',][selected].max())
        levels = min(levels, max(1, capacity))
    allowance = getattr(task, 'remaining_splits', settings.search_splits)
    if allowance is not None:
        # Reserve one split per fallback parent and budget 2**levels - 1 splits per activation parent.
        activation_budget = max(0, allowance-(len(batch)-len(selected)))
        levels = min(levels, max(1, (1+activation_budget//len(selected)).bit_length()-1))
    return levels


@beartype
def expand(batch, task, table, selected, levels):
    # Rank distinct parent decisions once and enumerate every sign combination before bounding.
    count = min(max(levels, task.settings.branch_candidates), table.points.shape[1])
    locations, scores = rank(batch, task, table, selected, count)
    choices = ordered(table, selected, locations, scores, min(levels, count), separate_points=False)
    levels = min(levels, int((choices >= 0).sum(1).min()))
    branch = batch.select(selected)
    parents = torch.arange(len(selected), device=selected.device)
    for column in choices[:, :levels].unbind(1):
        location = column[parents]
        branch = children(branch, table.layers[location], table.coordinates[location],
                          table.points[selected[parents], location], table.names)
        parents = parents.repeat(2)
    return branch
