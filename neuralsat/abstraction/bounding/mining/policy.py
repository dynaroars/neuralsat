from beartype import beartype
import torch
from ....common.registry import Registry
from ...constraints.hidden.sparse import allocate
from .bank import constraint, pack, restore, retain
from .candidates import candidates
from .context import CertifiedScore
from .indicator import mine as mine_indicator
from .value import mine as mine_value
from .selection import select
from .nonlinear import mine as mine_nonlinear


policies = Registry('hidden constraint mining')


@policies.register('disabled', 'biccos')
@beartype
def disabled(context, base, warm):
    # Preserve the original bounding path when hidden mining is disabled.
    return base


@beartype
def __mine(context, base):
    # Build a new certified bank without changing any inherited multiplier slot.
    selected = candidates(context, base)
    indicator = allocate(base.lower, context.settings.mining_max_cuts, 3)
    if selected is not None and not context.expired:
        indicator = mine_indicator(context, base, selected)
    records = [] if context.expired else mine_value(context, base)
    if not context.expired:
        records.extend(mine_nonlinear(context, base))
    return {'indicator': indicator, 'value': pack(records, base.lower, context.settings.mining_max_cuts)}


@beartype
def __bound(context, base, cuts, warm, iterations):
    # Compare one cut claim against the independent plain claim using whole-domain scores.
    initial = base.state.detached()
    if warm is not None:
        for cut in cuts:
            if cut.name in warm.beta:
                initial.beta[cut.name] = warm.beta[cut.name]
    return context.bound(extra=cuts, warm=initial, iterations=iterations,
                         score=CertifiedScore(context.score, cuts), stop=context.stop)


@policies.register('certified')
@beartype
def certified(context, base, warm):
    # Mine at configured descendant intervals and preserve stable, ancestor-scoped banks through BaB.
    metadata = {} if warm is None else warm.mining
    groups = {name.split('/')[0] for name in metadata if '/' in name}
    banks = {group: restore(warm, group) for group in groups}
    age = metadata.get('age', torch.zeros_like(base.lower[:, :1], dtype=torch.long))+1
    rounds = metadata.get('rounds', torch.zeros_like(age)).clone()
    previous_rounds = rounds.clone()
    due = ((age % context.settings.mining_interval == 0) | (rounds == 0)) & (rounds < context.settings.mining_rounds)
    added = []
    for index in range(context.settings.mining_rounds):
        eligible = due & (previous_rounds == index)
        if not bool(eligible.any()) or context.expired:
            continue
        for kind, data in __mine(context, base).items():
            data['active'] &= eligible[..., None]
            name = f'{kind}@{index}'
            previous = banks.get(name)
            if previous is not None:
                for field, value in data.items():
                    mask = eligible.reshape(eligible.shape[0], *((1,)*(value.ndim-1)))
                    data[field] = torch.where(mask, value, previous[field])
            banks[name] = data
            added.append(name)
        rounds += eligible.to(rounds.dtype)
    cuts = tuple(constraint(context, group, data) for group, data in sorted(banks.items()) if bool(data['active'].any()))
    if context.settings.mining_intermediate:
        from .intermediate import tighten
        tighten(context, cuts)
    result = base
    iterations = context.settings.mining_keep_iterations if added else context.settings.branch_iterations
    for name in added:
        data = banks[name]
        for slot in range(data['active'].shape[2]):
            if context.expired or (context.stop is not None and context.stop(result.lower)):
                break
            active = torch.zeros_like(data['active'])
            active[:, :, slot] = data['active'][:, :, slot]
            if not bool(active.any()):
                continue
            cut = constraint(context, name, data | {'active': active})
            result = select(result, __bound(context, base, (cut,), None, iterations))
    if cuts and not context.expired and not (context.stop is not None and context.stop(result.lower)):
        result = select(result, __bound(context, base, cuts, warm, iterations))
    retain(result.state, banks)
    result.state.mining.update(age=age.detach(), rounds=rounds.detach())
    return result
