from beartype import beartype
import torch
from ...constraints.hidden.sparse import HiddenCuts, allocate
from .fixed_phases import transforms


@beartype
def constraint(context, kind, data):
    # Bind stored graph indices to the same ordered graph used during certification.
    names = tuple(node.name for node in context.graph.nodes)
    shapes = tuple(tuple(context.bounds[name].lower.shape[1:]) for name in names)
    family = kind.split('@')[0]
    simplified = transforms.resolve(family)(context, data)
    return HiddenCuts('__hidden_'+kind, family, names, shapes, simplified)


@beartype
def emit(context, candidates, literals, certificate, active):
    # Encode the complement of a certified sign case as an objective-local indicator clause.
    data = allocate(certificate, 1, 3)
    indices = {node.name: index for index, node in enumerate(context.graph.nodes)}
    lookup = torch.tensor([indices[node.name] for node in candidates.nodes], device=certificate.device)
    positive = 0
    for slot, (node, coordinate, sign) in enumerate(literals):
        data['node'][:, :, 0, slot] = lookup[node][:, None]
        data['coordinate'][:, :, 0, slot] = coordinate[:, None]
        data['coefficient'][:, :, 0, slot] = sign
        positive += sign > 0
    data['rhs'][:, :, 0] = positive-1
    data['active'][:, :, 0] = active
    data['certificate'][:, :, 0] = certificate
    return data


@beartype
def pack(records, prototype, capacity):
    # Keep the strongest measured cuts independently for every domain and objective row.
    result = allocate(prototype, capacity, 3)
    if not records:
        return result
    gains = torch.cat([gain[..., None] for _, gain in records], dim=2)
    count = min(capacity, gains.shape[2])
    _, order = gains.topk(count, dim=2)
    for name in result:
        value = torch.cat([data[name] for data, _ in records], dim=2)
        index = order.reshape(*order.shape, *((1,)*(value.ndim-3))).expand(*order.shape, *value.shape[3:])
        result[name][:, :, :count] = value.gather(2, index)
    return result


@beartype
def restore(state, kind):
    # Restore a cut family without changing the order of its multiplier slots.
    prefix = kind+'/'
    return {name[len(prefix):]: value for name, value in state.mining.items() if name.startswith(prefix)}


@beartype
def retain(state, banks):
    # Detach certificate metadata before placing it into the batched domain queue.
    state.mining = {kind+'/'+name: value.detach() for kind, data in banks.items() for name, value in data.items()}
