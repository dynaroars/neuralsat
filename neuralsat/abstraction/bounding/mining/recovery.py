from dataclasses import replace
from beartype import beartype
import torch
from .fresh_history import rebuild
from .scope import phase_histories
from .rounds import eligible, attempted


@beartype
def recover(pool, problem, batch, selected, budget, seen):
    # Reprove rejected or empty descendant histories over their complete original root domain.
    if pool.root is None or budget.expired or ('split', 'sign') not in batch.cache.tensors:
        return
    valid, _ = phase_histories(pool, batch)
    identities = batch.tensors['objective',].tolist()
    lookup = {identity: row for row, identity in enumerate(pool.root.tensors['objective',].tolist())}
    indices = eligible(pool, identities, selected & valid, lookup, seen)
    configured = replace(pool.settings, clipping='disabled', mining_intermediate=False, refine_children=False,
                         child_interval_policy='propagated', optimize_intermediate=False,
                         slope_iterations=pool.settings.conflict_recheck_iterations,
                         branch_iterations=pool.settings.conflict_recheck_iterations)
    for start in range(0, len(indices), pool.settings.search_batch_size):
        if budget.expired:
            break
        current = indices[start:start+pool.settings.search_batch_size]
        rows = torch.tensor(current, device=batch.tensors['bound',].device)
        roots = torch.tensor([lookup[identities[row]] for row in current], device=rows.device)
        attempted(pool, [identities[row] for row in current], seen)
        trial, templates, empty = rebuild(pool, pool.root.select(roots), batch.select(rows))
        if budget.expired:
            break
        if bool(empty.any()):
            proof = trial.select(empty.nonzero().flatten())
            for objective, value in templates.items():
                proof.tensors['cache', 'certified', objective] = value[empty]
            pool.observe_empty(proof)
        remaining = (~empty).nonzero().flatten()
        if not remaining.numel() or budget.expired:
            continue
        trial = trial.select(remaining)
        cache = trial.cache
        # Fresh objective certificates must not inherit the source's restricted scalar bounds.
        _, _, possible, _ = problem.bound(trial.inputs, configured, budget, cache)
        if budget.expired:
            break
        trial.retain(cache)
        pool.observe(trial, ~possible)
