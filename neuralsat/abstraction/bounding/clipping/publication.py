from math import prod
from beartype import beartype
import torch
from ...representation.wedges.state import dense


@beartype
def publish(bank, name, roots, positions, result, settings):
    # Reuse existing signed CROWN rows within the plane bank's remaining memory allowance.
    row_bytes = 2*(1+sum(value.lower[0].numel() for value in bank.inputs.values()))*bank.bias.element_size()
    available = max(0, settings.clipping_cache_bytes-bank.bytes)
    materialized = sum(prod(value.shape)*bank.bias.element_size() for value in result.input_wedges.values())
    if materialized > available:
        return
    keys, batches, columns, seen = [], [], [], set()
    for batch, root in enumerate(bank.aliases[roots].tolist()):
        for column, coordinate in enumerate(positions.tolist()):
            key = (root, name, coordinate)
            if key not in bank.indices and key not in seen and (len(keys)+1)*row_bytes <= available:
                keys.append(key)
                batches.append(batch)
                columns.append(column)
                seen.add(key)
    if not keys:
        return
    batch = torch.tensor(batches, device=bank.bias.device)[:, None]
    column = torch.tensor(columns, device=bank.bias.device)[:, None]
    column = column+torch.tensor([0, positions.numel()], device=bank.bias.device)
    bias = result.intercept[batch, column].detach()
    wedges = {}
    for key, interval in bank.inputs.items():
        wedges[key] = (dense(result.input_wedges[key])[batch, column].detach() if key in result.input_wedges else
                       bias.new_zeros(len(keys), 2, *interval.lower.shape[1:]))
    offset = bank.bias.shape[0]
    bank.bias = torch.cat((bank.bias, bias))
    bank.wedges = {key: torch.cat((value, wedges[key])) for key, value in bank.wedges.items()}
    bank.indices.update({key: offset+index for index, key in enumerate(keys)})
    bank.bytes += len(keys)*row_bytes
