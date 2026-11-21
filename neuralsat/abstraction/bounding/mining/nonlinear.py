from beartype import beartype
import torch
from ...constraints.hidden.sparse import allocate
from .expressions import candidates, append
from .cover import certify
from .planes import consequences
from .indicator import measured


@beartype
def mine(context, base):
    # Route certified product, square, and polynomial facts through the shared affine beta fold.
    records = []
    indices = {node.name: index for index, node in enumerate(context.graph.nodes)}
    for expression in candidates(context, base):
        if context.expired:
            break
        augmented, output = append(context, expression)
        _, lower, relative_lower, lower_certificate = certify(augmented, {output: torch.ones_like(base.lower)}, base.lower)
        if context.expired:
            break
        _, negative, relative_negative, upper_certificate = certify(augmented, {output: -torch.ones_like(base.lower)}, base.lower)
        boxes = tuple((context.bounds[name].lower.reshape(base.lower.shape[0], -1)[:, index],
                       context.bounds[name].upper.reshape(base.lower.shape[0], -1)[:, index])
                      for name, index in expression.variables)
        absolute = [(coefficient, rhs, torch.full_like(lower, torch.inf))
                    for coefficient, rhs in consequences(boxes, expression.products, lower, -negative)]
        certificate = torch.minimum(lower_certificate, upper_certificate)
        relative = [(coefficient, rhs, certificate)
                    for coefficient, rhs in consequences(boxes, expression.products, relative_lower, -relative_negative)]
        for coefficients, rhs, certificate in absolute+relative:
            if context.expired:
                break
            data = allocate(base.lower, 1, 3)
            for slot, (name, coordinate) in enumerate(expression.variables):
                data['node'][:, :, 0, slot] = indices[name]
                data['coordinate'][:, :, 0, slot] = coordinate
                data['coefficient'][:, :, 0, slot] = coefficients[:, slot, None]
            ceiling = sum(torch.maximum(coefficients[:, slot]*box[0], coefficients[:, slot]*box[1])
                          for slot, box in enumerate(boxes))[:, None]
            data['rhs'][:, :, 0] = rhs
            data['certificate'][:, :, 0] = certificate
            data['active'][:, :, 0] = torch.isfinite(rhs) & (rhs < ceiling-context.settings.mining_tolerance)
            if bool(data['active'].any()):
                records.append(measured(context, base, 'value', data))
    return records
