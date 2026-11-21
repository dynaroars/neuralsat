from beartype import beartype
from dataclasses import replace
import torch
from ....common.registry import Registry
from .bank import restore, constraint
from .context import CertifiedScore


preparations = Registry('hidden constraint preparation')


@preparations.register('disabled', 'certified')
@beartype
def unchanged(context, warm):
    # Preserve ordinary optimization and the separately requested experimental probing policy.
    return context.constraints, context.score, ()


@preparations.register('biccos')
@beartype
def learned(context, warm):
    # Optimize inherited learned clauses jointly with slopes and split multipliers in one bound pass.
    metadata = {} if warm is None else warm.mining
    families = sorted({name.split('/')[0] for name in metadata if '/' in name})
    cuts = tuple(constraint(context, name, restore(warm, name)) for name in families)
    replays = ()
    if cuts and any(cut.name in warm.beta and bool((warm.beta[cut.name] != 0).any()) for cut in cuts):
        names = {cut.name for cut in cuts}
        plain = replace(warm, beta={name: torch.zeros_like(value) if name in names else value
                                    for name, value in warm.beta.items()}, mining={})
        replays = (plain,)
    return context.constraints+cuts, CertifiedScore(context.score, cuts), replays
