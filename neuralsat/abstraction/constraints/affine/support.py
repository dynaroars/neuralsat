from beartype import beartype
import torch


@beartype
def used(cache, objectives=None):
    # Retain a split when any mapped sign or affine-relation multiplier participates in its proof.
    sign = cache.tensors['split', 'sign']
    slots = torch.arange(sign.shape[1], device=sign.device).expand_as(sign)
    mapping = cache.resources.get('split_support', {'__activation_splits': torch.where(sign != 0, slots, -1)})
    keep = torch.zeros_like(sign, dtype=torch.bool)
    for key, beta in cache.tensors.items():
        if key[0] != 'beta' or key[2] not in mapping or (objectives is not None and key[1] not in objectives):
            continue
        origin = mapping[key[2]]
        width = min(beta.shape[-1], origin.shape[1])
        origin = origin[:, :width]
        active = (beta[:, :, :width] > 0).any(1) & (origin >= 0)
        counts = torch.zeros_like(sign, dtype=torch.long).scatter_add_(1, origin.clamp(min=0), active.long())
        keep |= counts > 0
    return keep & (sign != 0)
