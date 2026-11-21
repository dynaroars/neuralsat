from beartype import beartype
import torch
from ..policies.activation import children


@beartype
def rank(batch, task, table, selected, count):
    # Probe both score families and discard repeated coordinates before ranking partitions.
    candidates = tuple(score[selected].topk(count, 1) for score in table.scores)
    locations = torch.cat([value.indices for value in candidates], 1)
    valid = torch.cat([value.values > task.settings.branch_score_floor for value in candidates], 1)
    scores = table.points.new_full(locations.shape, -torch.inf)
    enabled = valid.nonzero()
    capacity = task.settings.search_batch_size * task.settings.branch_probe_batch_multiplier
    for start in range(0, enabled.shape[0], capacity):
        if task.budget.expired:
            break
        entries = enabled[start:start+capacity]
        rows, ranks = entries.unbind(1)
        parent, choice = selected[rows], locations[rows, ranks]
        trial = children(batch.select(parent), table.layers[choice], table.coordinates[choice],
                         table.points[parent, choice], table.names)
        scores[rows, ranks] = task.combine_probe(task.probe(trial).reshape(2, -1).T)
    order = scores.argsort(dim=1, descending=True, stable=True)
    locations, scores = locations.gather(1, order), scores.gather(1, order)
    duplicate = (locations[:, :, None] == locations[:, None, :]).tril(-1).any(-1)
    scores = scores.masked_fill(duplicate, -torch.inf)
    order = scores.argsort(dim=1, descending=True, stable=True)
    return locations.gather(1, order), scores.gather(1, order)
