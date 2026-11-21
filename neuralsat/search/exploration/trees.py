from dataclasses import replace
from beartype import beartype
import torch
from ..domains.storage import DomainStorage
from . import strategies
from .task import ExploratoryTask
from .variants import alternative
from .expansion import BatchExpansion


@strategies.register('multi_tree')
@beartype
def explore(task, policy, settings, budget, splits, engine):
    # Learn across complete alternative trees and resume the best covering frontier for each root.
    original = task.root
    unresolved = original
    configured = replace(settings, search_batch_size=settings.exploration_batch_size, domain_order=settings.exploration_order)
    frontiers = []
    for rank in range(settings.exploration_trees):
        if budget.expired or (settings.search_splits is not None and splits >= settings.search_splits):
            break
        temporary = ExploratoryTask(task, unresolved, configured)
        branching = BatchExpansion(alternative(policy, rank), settings.exploration_target_batch)
        result = engine(temporary, branching, configured, budget, splits)
        splits = result.splits
        if result.finished:
            return task.result(result.storage, result.reason, splits)
        frontiers.append(result.storage)
        # Restart only roots whose complete exploratory cover still contains unresolved leaves.
        identities = result.storage.values(('objective',)).unique().to(original.tensors['objective',].device)
        selected = torch.isin(unresolved.tensors['objective',], identities).nonzero().flatten()
        unresolved = unresolved.select(selected)
    if not frontiers:
        return engine(task, policy, settings, budget, splits)
    restored = __restore(task, original, frontiers, settings)
    restored = __rebound(task, original, restored, settings, budget)
    return engine(task, policy, settings, budget, splits, storage=restored)


@beartype
def __rebound(task, original, storage, settings, budget):
    # Apply shared cuts in bounded batches while retaining unevaluated leaves after timeout.
    empty = original.select(torch.empty(0, device=original.tensors['bound',].device, dtype=torch.long))
    result = DomainStorage(empty, settings)
    for start in range(0, len(storage), settings.search_batch_size):
        selected = storage.select(torch.arange(start, min(start+settings.search_batch_size, len(storage))))
        if not budget.expired:
            task.evaluate(selected)
            selected = task.prune(selected)
        result.append(selected)
    return result


@beartype
def __restore(task, original, frontiers, settings):
    # Choose whole root covers rather than mixing incompatible leaves from different trees.
    empty = original.select(torch.empty(0, device=original.tensors['bound',].device, dtype=torch.long))
    restored = DomainStorage(empty, settings)
    for identity in original.tensors['objective',].unique().tolist():
        choices = []
        for tree, frontier in enumerate(frontiers):
            rows = (frontier.values(('objective',)) == identity).nonzero().flatten()
            priority = task.priority(frontier.values(('bound',))[rows])
            worst = float(priority.max()) if rows.numel() else -torch.inf
            blocked = int(frontier.values(('terminal',))[rows].sum())
            choices.append(((blocked, rows.numel(), worst, tree), rows))
        (_, _, _, tree), rows = min(choices, key=lambda value: value[0])
        for start in range(0, rows.numel(), settings.search_batch_size):
            restored.append(frontiers[tree].select(rows[start:start+settings.search_batch_size]))
    return restored
