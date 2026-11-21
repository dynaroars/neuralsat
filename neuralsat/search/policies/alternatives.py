from dataclasses import dataclass
from functools import singledispatch
from beartype import beartype
import torch
from ..domains.batch import DomainBatch
from ..scoring.table import collect
from ..scoring.filtering import rank
from ..scoring.partitions import ordered
from .activation import children
from .fsb import FSB
from .width import Width


@beartype
@dataclass
class AlternativeResult:
    # Associate every exploratory child with its original parent and complete binary partition.
    children: DomainBatch
    parent_index: torch.Tensor
    pair_id: torch.Tensor


@singledispatch
def alternatives(policy, batch, task, count):
    # Require a registered partition mapping before exploring overlapping alternatives.
    raise NotImplementedError(f'Alternative partitions are unavailable for {type(policy).__name__}.')


@alternatives.register(Width)
def __width(policy, batch, task, count):
    # Retain the widest-coordinate partition with its interleaved child identities.
    if count <= 0:
        return __empty(batch)
    allowance = getattr(task, 'remaining_splits', None)
    selected = torch.arange(len(batch), device=batch.tensors['bound',].device)[:allowance]
    if not selected.numel():
        return __empty(batch)
    result = policy.split(batch.select(selected), task)
    parents = selected[result.branched]
    return AlternativeResult(result.children, parents.repeat_interleave(2),
                             torch.arange(parents.numel(), device=parents.device).repeat_interleave(2))


@alternatives.register(FSB)
def __fsb(policy, batch, task, count):
    # Bound distinct single-neuron alternatives without recursively extending their histories.
    if count <= 0 or not len(batch):
        return __empty(batch)
    table = collect(task.problem.graph, batch)
    if not table.points.shape[1]:
        return alternatives(Width(), batch, task, count)
    active = torch.isfinite(table.scores[0]).any(1)
    selected = active.nonzero().flatten()
    families, parents, pairs = [], [], []
    if selected.numel():
        width = min(count, table.points.shape[1])
        locations, scores = rank(batch, task, table, selected, width)
        chosen = ordered(table, selected, locations, scores, width)
        rows, columns = (chosen >= 0).nonzero().unbind(1)
        origin, choice = selected[rows], chosen[rows, columns]
        allowance = getattr(task, 'remaining_splits', None)
        origin, choice = origin[:allowance], choice[:allowance]
        if origin.numel():
            families.append(children(batch.select(origin), table.layers[choice], table.coordinates[choice],
                                     table.points[origin, choice], table.names))
            parents.append(origin.repeat(2))
            pairs.append(torch.arange(origin.numel(), device=origin.device).repeat(2))
    stable = (~active).nonzero().flatten()
    allowance = getattr(task, 'remaining_splits', None)
    used = sum(value.numel()//2 for value in pairs)
    stable = stable[:None if allowance is None else max(0, allowance-used)]
    if stable.numel():
        fallback = alternatives(Width(), batch.select(stable), task, count)
        families.append(fallback.children)
        parents.append(stable[fallback.parent_index])
        pairs.append(fallback.pair_id+used)
    if not families:
        return __empty(batch)
    return AlternativeResult(DomainBatch.concatenate(families), torch.cat(parents), torch.cat(pairs))


@beartype
def __empty(batch):
    # Return no partitions when the caller has no remaining exploratory work.
    indices = torch.empty(0, device=batch.tensors['bound',].device, dtype=torch.long)
    return AlternativeResult(batch.select(indices), indices, indices)
