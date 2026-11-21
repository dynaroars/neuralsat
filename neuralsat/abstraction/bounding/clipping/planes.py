from functools import singledispatch
from beartype import beartype
import torch
from ..optimization.parameters import initialize
from ..propagation.crown import backward
from ...representation.wedges.state import dense
from ...constraints.affine.splits import SplitConstraint
from .extraction import rows
from .halfspaces import Halfspaces
from .schedule import history


@beartype
def extract(graph, values, inputs, constraints, cache, settings, budget):
    # Reuse signed root planes for split histories and retain generic constraint extraction.
    pieces = [piece for constraint in constraints
              for piece in certificates(constraint, graph, values, inputs, cache, settings, budget)]
    if not pieces:
        return None
    coefficients = {name: torch.cat([dense(wedges[name]) if name in wedges else
                                     bias.new_zeros(*bias.shape, *interval.lower.shape[1:])
                                     for wedges, bias in pieces], dim=1) for name, interval in inputs.items()}
    return Halfspaces(coefficients, torch.cat([bias for _, bias in pieces], dim=1))


@singledispatch
def certificates(constraint, graph, values, inputs, cache, settings, budget):
    # Recompute generic affine constraint planes through registered row extraction.
    pieces = []
    for start in range(0, constraint.rhs.shape[1], settings.clipping_chunk_size):
        if budget is not None and budget.expired:
            break
        count = min(settings.clipping_chunk_size, constraint.rhs.shape[1]-start)
        extracted = rows(constraint, start, count, values)
        if extracted is None:
            continue
        objectives, bias = extracted
        if objectives:
            ancestors = graph.ancestors(tuple(objectives))
            state = initialize(ancestors, values, count, settings)
            result = backward(ancestors, values, objectives, state)
            pieces.append((result.input_wedges, result.intercept+bias))
        else:
            pieces.append(({}, bias))
    return pieces


@certificates.register(SplitConstraint)
@beartype
def __splits(constraint: SplitConstraint, graph, values, inputs, cache, settings, budget):
    # Gather the lower plane for each signed neuron inequality without rebounding descendants.
    bank, roots = cache.resources['clipping_planes'], cache.tensors['root_id',]
    tensors = history(constraint.tensors, cache, settings)
    node, sign = tensors['node'], tensors['sign']
    coordinate = tensors['coordinate']
    rhs = tensors['point']*sign
    count = sign.shape[1]
    bias = torch.zeros_like(sign)
    wedges = {name: sign.new_zeros(*sign.shape, *value.lower.shape[1:]) for name, value in inputs.items()}
    for identifier, name in zip(constraint.identifiers, constraint.nodes, strict=True):
        active = (node == identifier) & (sign != 0)
        positions = torch.where(active, coordinate, 0)
        planes, ready = bank.gather(name, roots, positions, settings, budget, active)
        present = active & ready
        selected = torch.where(sign > 0, planes.bias[:, :count], planes.bias[:, count:])
        bias += torch.where(present, selected*sign.abs()-rhs, 0)
        for key, value in planes.wedges.items():
            shape = (*sign.shape, *((1,)*(value.ndim-2)))
            selected = torch.where((sign > 0).reshape(shape), value[:, :count], value[:, count:])
            wedges[key] += selected*(present*sign.abs()).reshape(shape)
    return [(wedges, bias)]
