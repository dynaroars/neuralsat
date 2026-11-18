from beartype import beartype
import torch


@beartype
def children(batch, node_ids, coordinates, points, names):
    # Partition selected activation coordinates while duplicating the full parent relaxation state.
    parents = torch.arange(len(batch), device=points.device).repeat(2)
    result = batch.select(parents)
    node_ids, coordinates, points = (value.repeat(2) for value in (node_ids, coordinates, points))
    rows = torch.arange(len(result), device=points.device)
    sides = rows < len(batch)
    depth = result.tensors['depth',]
    result.extend_history(int(depth.max())+1)
    result.tensors['cache', 'split', 'node'][rows, depth] = node_ids
    result.tensors['cache', 'split', 'coordinate'][rows, depth] = coordinates
    result.tensors['cache', 'split', 'point'][rows, depth] = points
    result.tensors['cache', 'split', 'sign'][rows, depth] = torch.where(sides, -torch.ones_like(points), torch.ones_like(points))
    result.tensors['history_coordinate',][rows, depth] = coordinates
    result.tensors['history_value',][rows, depth] = points
    result.tensors['history_side',][rows, depth] = sides
    for index, name in enumerate(names):
        selected = node_ids == index
        lower = result.tensors['cache', 'lower', name].unsqueeze(-1).flatten(1)
        upper = result.tensors['cache', 'upper', name].unsqueeze(-1).flatten(1)
        left, right = selected & ~sides, selected & sides
        upper[rows[left], coordinates[left]] = points[left]
        lower[rows[right], coordinates[right]] = points[right]
    result.tensors['depth',] = depth+1
    return result
