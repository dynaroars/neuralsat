from beartype import beartype
import torch
from .domains.storage import DomainStorage
from .domains.scheduling import schedulers
from .exploration import strategies


@beartype
def run(task, policy, settings, budget, splits=0):
    # Apply the configured frontier preparation around the same batched branch-and-bound engine.
    return strategies.resolve(settings.exploration)(task, policy, settings, budget, splits, __run)


@beartype
def __run(task, policy, settings, budget, splits=0, storage=None):
    # Run one batched branch-and-bound loop with task-provided bounds, pruning, and stopping rules.
    storage = DomainStorage(task.prune(task.root), settings) if storage is None else storage
    scheduler = schedulers.resolve(settings.domain_order)
    reason = task.stop(storage)
    while reason is None:
        if budget.expired:
            reason = 'timeout'
            break
        if settings.search_splits is not None and splits >= settings.search_splits:
            reason = 'split_limit'
            break
        eligible = ~storage.values(('terminal',))
        if settings.search_depth is not None:
            eligible &= storage.values(('depth',)) < settings.search_depth
        candidates = eligible.nonzero().flatten()
        if not candidates.numel():
            reason = 'domain_limit'
            break
        remaining = settings.search_batch_size if settings.search_splits is None else settings.search_splits-splits
        count = min(settings.search_batch_size, remaining, candidates.numel())
        chosen = scheduler.select(storage, candidates, count, task)
        parents = storage.select(chosen)
        task.remaining_splits = None if settings.search_splits is None else settings.search_splits-splits
        branch = policy.split(parents, task)
        if budget.expired:
            reason = 'timeout'
            break
        children, branched = branch.children, branch.branched
        storage.columns['terminal',][chosen[~branched.cpu()]] = True
        if not len(children):
            continue
        children = task.prune(children)
        if len(children) and not branch.evaluated:
            task.evaluate(children)
        children = task.prune(children)
        storage.replace(chosen[branched.cpu()], children)
        splits += branch.count
        reason = task.stop(storage)
    return task.result(storage, reason, splits)
