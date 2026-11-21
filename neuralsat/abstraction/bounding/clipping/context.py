from beartype import beartype
import torch
from .bank import PlaneBank
from ..optimization.policy import scope


@beartype
def initialize(graph, inputs, cache, settings):
    # Bind immutable root planes and queue only the identity of each original input domain.
    if settings.clipping == 'disabled':
        return
    bank = cache.resources.get('clipping_planes')
    if bank is None:
        if ('root_id',) in cache.tensors:
            raise ValueError('Clipping root identities require their original plane resource.')
        with scope(settings):
            cache.resources['clipping_planes'] = PlaneBank(graph, inputs)
        prototype = next(iter(inputs.values())).lower
        cache.tensors['root_id',] = torch.arange(prototype.shape[0], device=prototype.device)
    elif bank.graph is not graph:
        raise ValueError('Clipping planes cannot be shared between different computation graphs.')
