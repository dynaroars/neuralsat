from beartype import beartype
import torch
from ...abstraction.constraints.affine.splits import initialize
from ..domains.batch import DomainBatch
from ..scoring.table import collect
from . import policies
from .activation import children
from .result import BranchResult
from .width import Width


@beartype
class FSB:
    # Filter primary and backup reference candidates with fixed-slope child probes.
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
        if selected.numel():
            choice = self.__choose(batch, task, table, selected)
            families.append(children(batch.select(selected), table.layers[choice], table.coordinates[choice],
                                     table.points[selected, choice], table.names))
        stable = (~active).nonzero().flatten()
        if stable.numel():
            fallback = Width().split(batch.select(stable), task)
            branched[stable] = fallback.branched
            families.append(fallback.children)
        return BranchResult(DomainBatch.concatenate(families), branched)

    def __choose(self, batch, task, table, selected):
        # Compare both candidate families using bounded temporary batches and task-defined child reduction.
        count = min(task.settings.branch_candidates, table.points.shape[1])
        candidates = tuple(score[selected].topk(count, 1) for score in table.scores)
        locations = torch.cat([value.indices for value in candidates], 1)
        valid = torch.cat([value.values > task.settings.branch_score_floor for value in candidates], 1)
        chosen = table.scores[0][selected].argmax(1)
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
        best, rank = scores.max(1)
        improved = best > -torch.inf
        chosen[improved] = locations[improved, rank[improved]]
        return chosen


policies.register('fsb')(FSB())
