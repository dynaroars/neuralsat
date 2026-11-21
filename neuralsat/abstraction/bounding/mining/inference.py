from dataclasses import replace
from beartype import beartype
import torch
from ....common.registry import Registry
from .history import influence, retained, multipliers, restore
from .rounds import eligible, attempted
from .recovery import recover


policies = Registry('conflict history inference')
proofs = Registry('conflict proof strategy')


@policies.register('disabled', 'certified')
@beartype
def unchanged(pool, problem, batch, selected, lower, previous, budget, supplied_cache=None, full=None):
    # Leave experimental probing and disabled mining outside BICCOS history rechecks.
    return None


@policies.register('biccos')
@beartype
def strengthen(pool, problem, batch, selected, lower, previous, budget, supplied_cache=None, full=None):
    # Reverify shorter phase histories together from original root bounds before learning their clauses.
    if lower is not None and previous is not None:
        influence(batch, lower, previous, pool.settings.conflict_score_bonus)
    if pool.root is None or budget.expired:
        return
    seen = set()
    if full is not None:
        recover(pool, problem, batch, full, budget, seen)
    if not bool(selected.any()) or ('split', 'sign') not in batch.cache.tensors:
        return
    proofs.resolve(pool.settings.conflict_proof)(pool, problem, batch, selected, lower, previous, budget, supplied_cache=supplied_cache, seen=seen)


@proofs.register('recheck')
@beartype
def recheck(pool, problem, batch, selected, lower, previous, budget, supplied_cache=None, seen=None):
    # Reverify beta-only and influence-selected proposals with their retained phase intervals.
    current = batch.cache if supplied_cache is None else supplied_cache
    strict = multipliers(current)
    combined = retained(current, pool.settings.conflict_drop_quantile)
    keep = torch.cat((strict, combined))
    occupied = batch.cache.tensors['split', 'sign'] != 0
    candidate = torch.cat((selected, selected & (strict != combined).any(1))) & (keep != occupied.repeat(2, 1)).any(1)
    lookup = {identity: row for row, identity in enumerate(pool.root.tensors['objective',].tolist())}
    sources = torch.arange(len(batch), device=lower.device).repeat(2)
    identities = batch.tensors['objective',].repeat(2).tolist()
    seen = set() if seen is None else seen
    indices = eligible(pool, identities, candidate, lookup, seen)
    if not indices:
        return
    device = lower.device
    rows = torch.tensor(indices, device=device)
    roots = torch.tensor([lookup[identities[row]] for row in indices], device=device)
    configured = replace(pool.settings, clipping='disabled', mining_intermediate=False,
                         branch_iterations=pool.settings.conflict_recheck_iterations,
                         child_interval_policy=pool.settings.conflict_interval_policy,
                         optimize_intermediate=False)
    for start in range(0, rows.numel(), pool.settings.search_batch_size):
        if budget.expired:
            break
        selected_rows = rows[start:start+pool.settings.search_batch_size]
        trial = restore(pool.root.select(roots[start:start+pool.settings.search_batch_size]),
                        batch.select(sources[selected_rows]), keep[selected_rows], pool.names)
        cache = trial.cache
        pool.apply(trial, cache)
        if budget.expired:
            break
        attempted(pool, [identities[row] for row in indices[start:start+pool.settings.search_batch_size]], seen)
        _, _, possible, _ = problem.bound(trial.inputs, configured, budget, cache)
        trial.retain(cache)
        pool.observe(trial, ~possible)


from .root_proof import prove
proofs.register('root')(prove)
