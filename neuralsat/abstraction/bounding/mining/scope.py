from beartype import beartype
import torch


@beartype
def original_boxes(pool, batch):
    # Require exact original endpoints before sharing a directly obtained phase certificate.
    identities = batch.tensors['objective',]
    valid = torch.ones_like(identities, dtype=torch.bool)
    for name, interval in batch.inputs.items():
        original = pool.inputs[name]
        for side in ('lower', 'upper'):
            expected = getattr(original, side).index_select(0, identities)
            valid &= (getattr(interval, side) == expected).reshape(len(batch), -1).all(1)
    return valid


@beartype
def phase_histories(pool, batch):
    # Accept only registered zero-threshold binary decisions with valid neuron coordinates.
    cache = batch.cache
    sign, node, point, coordinate = (cache.tensors['split', name] for name in ('sign', 'node', 'point', 'coordinate'))
    occupied = sign != 0
    phases = torch.tensor([pool.phases.get(name, -1) for name in pool.names]+[-1], device=node.device, dtype=torch.long)
    valid_node = (node >= 0) & (node < len(pool.names))
    safe = torch.where(valid_node, node, len(pool.names))
    mapped = phases[safe]
    invalid = ~valid_node | (mapped < 0) | (coordinate < 0)
    invalid |= (point != 0) | ((sign != 1) & (sign != -1))
    return ~(invalid & occupied).any(1), mapped
