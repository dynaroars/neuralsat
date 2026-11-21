from dataclasses import replace
from beartype import beartype
import torch
from .history import parameters, multipliers
from .rounds import eligible, attempted


@beartype
def prove(pool, problem, batch, selected, lower, previous, budget, supplied_cache=None, seen=None):
    # Certify full histories with frozen root relaxations and remove only unused proof multipliers.
    lookup = {identity: row for row, identity in enumerate(pool.root.tensors['objective',].tolist())}
    identities = batch.tensors['objective',].tolist()
    seen = set() if seen is None else seen
    indices = eligible(pool, identities, selected, lookup, seen)
    configured = replace(pool.settings, split_constraint_strategy='affine_phase', clipping='disabled', mining_intermediate=False, refine_children=False,
                         intermediate_iterations=0, child_interval_policy='fixed', optimize_intermediate=False,
                         slope_iterations=pool.settings.conflict_recheck_iterations,
                         branch_iterations=pool.settings.conflict_recheck_iterations)
    for start in range(0, len(indices), pool.settings.search_batch_size):
        if budget.expired:
            break
        rows = torch.tensor(indices[start:start+pool.settings.search_batch_size], device=lower.device)
        roots = torch.tensor([lookup[identities[row]] for row in rows.tolist()], device=lower.device)
        source = batch.select(rows)
        occupied = source.cache.tensors['split', 'sign'] != 0
        trial = parameters(pool.root.select(roots), source, occupied)
        cache = __prepare(pool, trial)
        if budget.expired:
            break
        attempted(pool, [identities[row] for row in indices[start:start+pool.settings.search_batch_size]], seen)
        _, _, possible, _ = problem.bound(trial.inputs, configured, budget, cache)
        objectives = {key[1] for key in cache.tensors if key[0] == 'certified'}
        if not objectives:
            continue
        proved = (~possible).nonzero().flatten()
        if not proved.numel():
            continue
        support = multipliers(cache, objectives)
        trial.retain(cache)
        if budget.expired:
            break
        replay = parameters(pool.root.select(roots[proved]), trial.select(proved), support[proved])
        verified = __prepare(pool, replay)
        fixed = replace(configured, slope_iterations=0, branch_iterations=0)
        _, _, possible, _ = problem.bound(replay.inputs, fixed, budget, verified)
        if budget.expired:
            break
        if any(key[0] == 'certified' for key in verified.tensors):
            replay.retain(verified)
            pool.observe(replay, ~possible)


@beartype
def __prepare(pool, trial):
    # Install valid shared cuts and freeze original root intervals without inherited scalar certificates.
    cache = trial.cache
    pool.apply(trial, cache)
    cache.tensors = {key: value for key, value in cache.tensors.items() if key[0] != 'certified'}
    trial.tensors = {key: value for key, value in trial.tensors.items() if key[:2] != ('cache', 'certified')}
    prototype = next(iter(trial.inputs.values())).lower
    cache.tensors['refined',] = torch.ones(len(trial), device=prototype.device, dtype=torch.bool)
    return cache
