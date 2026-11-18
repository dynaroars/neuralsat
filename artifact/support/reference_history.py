import torch


def restore(batch, names, histories, betas):
    # Reconstruct full reference split constraints and their warm multipliers in native global history slots.
    if len(histories) != len(batch) or len(betas) != len(batch):
        raise ValueError('Reference histories and multipliers must match the selected parent batch.')
    counts = [sum(len(history[name][0]) for name in names) for history in histories]
    capacity = max(counts, default=0)
    batch.extend_history(capacity+1)
    prototype = batch.tensors['bound',]
    width = batch.tensors['cache', 'split', 'node'].shape[1]
    multipliers = prototype.new_zeros((len(batch), 1, width))
    batch.tensors['depth',] = torch.tensor(counts, device=prototype.device, dtype=torch.long)
    for parent, (history, beta) in enumerate(zip(histories, betas, strict=True)):
        offset = 0
        for node, name in enumerate(names):
            locations, signs, points = history[name]
            count = len(locations)
            if not count:
                continue
            slots = slice(offset, offset+count)
            coordinates = torch.as_tensor(locations, device=prototype.device, dtype=torch.long)
            directions = torch.as_tensor(signs, device=prototype.device, dtype=prototype.dtype)
            values = torch.as_tensor(points, device=prototype.device, dtype=prototype.dtype)
            if len(directions) != count or len(values) != count:
                raise ValueError('Reference split coordinates, signs, and thresholds must align.')
            batch.tensors['cache', 'split', 'node'][parent, slots] = node
            batch.tensors['cache', 'split', 'coordinate'][parent, slots] = coordinates
            batch.tensors['cache', 'split', 'sign'][parent, slots] = -directions
            batch.tensors['cache', 'split', 'point'][parent, slots] = values
            batch.tensors['history_coordinate',][parent, slots] = coordinates
            batch.tensors['history_value',][parent, slots] = values
            batch.tensors['history_side',][parent, slots] = directions > 0
            if beta is not None and name in beta:
                values = torch.as_tensor(beta[name], device=prototype.device, dtype=prototype.dtype)
                if values.numel() != count:
                    raise ValueError('Reference split multipliers must match their node history.')
                multipliers[parent, 0, slots] = values.flatten()
            offset += count
    batch.tensors['cache', 'beta', ('verification',), '__activation_splits'] = multipliers
    batch.tensors['cache', 'refined'] = torch.ones(len(batch), device=prototype.device, dtype=torch.bool)
    return batch
