from beartype import beartype
import torch
from ...abstraction.constraints.affine.splits import initialize
from ..domains.batch import DomainBatch
from ..scoring.table import collect
from ..scoring.filtering import rank
from . import policies
from .activation import children
from .result import BranchResult
from .width import Width
from .packing import depth, expand


@beartype
class FSB:
    # Filter primary and backup reference candidates with fixed-slope child probes.
    def __init__(self, rank=None):
        # Use an explicit rank for single-level branching in alternative search trees.
        self.rank = rank

    def prepare(self, inputs, cache, settings):
        # Reserve a small extensible history before optimizing root bounds.
        initialize(inputs, cache, settings)

    def split(self, batch, task):
        # Choose independent activation decisions and preserve separate handling of stable domains.
        table = collect(task.problem.graph, batch)
        if not table.points.shape[1]:
            return Width().split(batch, task)
        active = torch.isfinite(table.scores[0]).any(1)
        selected = active.nonzero().flatten()
        families = []
        branched = active.clone()
        split_parents = selected.numel()
        if selected.numel():
            families.append(self.__activate(batch, task, table, selected))
        stable = (~active).nonzero().flatten()
        if stable.numel():
            fallback = Width().split(batch.select(stable), task)
            branched[stable] = fallback.branched
            families.append(fallback.children)
            split_parents += len(fallback.children)//2
        result = DomainBatch.concatenate(families)
        return BranchResult(result, branched, splits=len(result)-split_parents)

    def __activate(self, batch, task, table, selected):
        # Apply either one FSB decision or a complete sequence for a small batch.
        levels = depth(batch, selected, task) if self.rank is None else 1
        if levels > 1:
            return expand(batch, task, table, selected, levels)
        choice = self.__choose(batch, task, table, selected)
        return children(batch.select(selected), table.layers[choice], table.coordinates[choice],
                        table.points[selected, choice], table.names)

    def __choose(self, batch, task, table, selected):
        # Compare both candidate families using bounded temporary batches and task-defined child reduction.
        count = min(task.settings.branch_candidates, table.points.shape[1])
        chosen = table.scores[0][selected].argmax(1)
        locations, scores = rank(batch, task, table, selected, count)
        rank_index = (torch.isfinite(scores).sum(1)-1).clamp(min=0, max=self.rank or 0)
        best = scores.gather(1, rank_index[:, None]).squeeze(1)
        improved = best > -torch.inf
        chosen[improved] = locations[improved, rank_index[improved]]
        return chosen


policies.register('fsb')(FSB())
