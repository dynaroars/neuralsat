from beartype import beartype
import torch
from ....common.registry import Registry
from .candidates import phase_parent
from .history_phases import collect


transforms = Registry('hidden constraint phase substitution')


@transforms.register('value')
@beartype
def unchanged(context, data):
    # Preserve value inequalities whose variables are not binary phase indicators.
    return data


@transforms.register('indicator')
@beartype
def substitute(context, data):
    # Substitute explicitly fixed phase literals without changing cut slots or proof certificates.
    phases = collect(context.constraints)
    if not phases:
        return data
    coefficient = data['coefficient']
    occupied = (coefficient != 0) & data['active'][..., None]
    positions = occupied.flatten().nonzero().flatten()
    nodes = data['node'].flatten()[positions]
    capacity, width = coefficient.shape[-2:]
    objective_rows = coefficient.shape[1]
    updated = coefficient.clone(memory_format=torch.contiguous_format)
    rhs = data['rhs'].clone(memory_format=torch.contiguous_format)
    for identity in nodes.unique().tolist():
        if not 0 <= identity < len(context.graph.nodes):
            raise ValueError('Active cut literals must reference a declared graph node.')
        node = context.graph.nodes[identity]
        parent = phase_parent(node.operator, node.parents)
        if parent not in phases:
            continue
        selected = positions[nodes == identity]
        coordinates = data['coordinate'].flatten()[selected]
        values = phases[parent]
        if bool(((coordinates < 0) | (coordinates >= values.shape[1])).any()):
            raise ValueError('Active cut coordinates must lie within their graph node.')
        batch = selected//(objective_rows*capacity*width)
        phase = values[batch, coordinates]
        known = (phase == 1) | (phase == 2)
        selected = selected[known]
        contribution = coefficient.flatten()[selected]*(phase[known] == 2).to(coefficient)
        updated.flatten()[selected] = 0
        rhs.flatten().index_add_(0, selected//width, -contribution)
    return data | {'coefficient': updated, 'rhs': rhs}
