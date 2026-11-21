from beartype import beartype
import torch
from ...constraints.hidden.sparse import allocate
from ...representation.wedges.state import dense
from .cover import certify
from .indicator import measured
from .bank import pack


@beartype
def candidates(context, base):
    # Generate objective-directed singleton, pair, and triple rows on hidden graph nodes.
    rows = []
    indices = {node.name: index for index, node in enumerate(context.graph.nodes)}
    for name, wedge in base.result.wedges.items():
        if name in context.objectives or name not in indices:
            continue
        value = context.bounds[name]
        coefficient = dense(wedge).unsqueeze(-1).flatten(2)
        width = (value.upper-value.lower).reshape(value.lower.shape[0], -1)
        salience = coefficient.abs()*width[:, None]
        count = min(3, salience.shape[-1])
        scores, coordinates = salience.topk(count, dim=-1)
        weights = coefficient.gather(2, coordinates)
        weights = weights/weights.abs().sum(-1, keepdim=True).clamp(min=torch.finfo(weights.dtype).tiny)
        for size in range(1, count+1):
            for sign in (1, -1):
                data = allocate(base.lower, 1, 3)
                data['node'][:, :, 0, :size] = indices[name]
                data['coordinate'][:, :, 0, :size] = coordinates[..., :size]
                data['coefficient'][:, :, 0, :size] = sign*weights[..., :size]
                rows.append((float(scores[..., :size].sum()), name, data))
    return sorted(rows, key=lambda item: -item[0])[:context.settings.mining_value_candidates]


@beartype
def mine(context, base):
    # Certify hidden affine floors on an input cover and keep cuts with measured objective gains.
    records = []
    for _, name, data in candidates(context, base):
        if context.expired:
            break
        value = context.bounds[name]
        objective = value.lower.new_zeros((*base.lower.shape, value.lower[0].numel()))
        objective.scatter_add_(2, data['coordinate'][:, :, 0], data['coefficient'][:, :, 0])
        root, lower, relative, certificate = certify(context, {name: objective.reshape(*base.lower.shape, *value.lower.shape[1:])}, base.lower)
        data['coefficient'].neg_()
        for floor, limit in ((lower, torch.full_like(certificate, torch.inf)), (relative, certificate)):
            cut = {name: value.clone() for name, value in data.items()}
            cut['rhs'][:, :, 0] = -floor
            cut['certificate'][:, :, 0] = limit
            cut['active'][:, :, 0] = torch.isfinite(floor) & (floor > root+context.settings.mining_tolerance)
            if bool(cut['active'].any()) and not context.expired:
                records.append(measured(context, base, 'value', cut))
    return records
