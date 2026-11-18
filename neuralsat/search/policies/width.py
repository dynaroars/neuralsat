from beartype import beartype
import torch
from . import policies
from .result import BranchResult


@beartype
class Width:
    # Bisect the widest input coordinate independently for every selected domain.
    def prepare(self, inputs, cache, settings):
        # Input partitions need no additional activation constraints.
        pass

    def split(self, batch, task=None):
        # Duplicate all parent state and update input endpoints and split histories in parallel.
        inputs = batch.inputs
        lower = torch.cat([value.lower.unsqueeze(-1).flatten(1) for value in inputs.values()], dim=1)
        upper = torch.cat([value.upper.unsqueeze(-1).flatten(1) for value in inputs.values()], dim=1)
        coordinate = (upper-lower).argmax(1)
        rows = torch.arange(len(batch), device=lower.device)
        lo, hi = lower[rows, coordinate], upper[rows, coordinate]
        middle = lo+(hi-lo)/2
        eligible = (lo < middle) & (middle < hi)
        parents = rows[eligible]
        children = batch.select(parents.repeat_interleave(2))
        locations = coordinate[eligible].repeat_interleave(2)
        points = middle[eligible].repeat_interleave(2)
        sides = torch.arange(len(children), device=lower.device) % 2 == 1
        offset = 0
        for name, value in inputs.items():
            width = value.lower[0].numel()
            selected = (locations >= offset) & (locations < offset+width)
            local = locations[selected]-offset
            child_rows = torch.arange(len(children), device=lower.device)[selected]
            left, right = child_rows[~sides[selected]], child_rows[sides[selected]]
            children.tensors['input_upper', name].unsqueeze(-1).flatten(1)[left, local[~sides[selected]]] = points[selected][~sides[selected]]
            children.tensors['input_lower', name].unsqueeze(-1).flatten(1)[right, local[sides[selected]]] = points[selected][sides[selected]]
            offset += width
        depth = children.tensors['depth',]
        if len(children):
            children.extend_history(int(depth.max())+1)
        rows = torch.arange(len(children), device=lower.device)
        children.tensors['history_coordinate',][rows, depth] = locations
        children.tensors['history_value',][rows, depth] = points
        children.tensors['history_side',][rows, depth] = sides
        children.tensors['depth',] = depth+1
        return BranchResult(children, eligible)


policies.register('width')(Width())
