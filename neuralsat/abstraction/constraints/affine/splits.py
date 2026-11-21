from beartype import beartype
import torch
from ...bounding.intervals.propagation import propagate
from .split_strategies import strategies


@beartype
class SplitConstraint:
    # Convert batched activation split histories into sparse nonpositive node inequalities.
    def __init__(self, names, shapes, tensors):
        # Bind stable node identifiers and the selected batch's coordinate and sign tensors.
        self.name = '__activation_splits'
        self.identifiers = tensors['node'][tensors['sign'] != 0].unique().tolist()
        self.nodes = tuple(names[index] for index in self.identifiers)
        self.shapes = shapes
        self.tensors = tensors
        self.rhs = tensors['point'] * tensors['sign']
        slots = torch.arange(self.rhs.shape[1], device=self.rhs.device).expand_as(self.rhs)
        self.history_slots = torch.where(tensors['sign'] != 0, slots, -1)

    def terms(self, multiplier):
        # Scatter each split multiplier onto its selected neuron without forming dense identities.
        terms = {}
        batch, rows, _ = multiplier.shape
        for index, name in zip(self.identifiers, self.nodes, strict=True):
            active = (self.tensors['node'] == index) * self.tensors['sign']
            weighted = multiplier * active[:, None]
            coordinates = self.tensors['coordinate'].clamp(min=0)[:, None].expand(-1, rows, -1)
            width = self.shapes[name].numel()
            # Inactive coordinates belong to other layers and must not index this layer's storage.
            coordinates = torch.where(active[:, None] != 0, coordinates, 0)
            value = multiplier.new_zeros(batch, rows, width).scatter_add(2, coordinates, weighted)
            terms[name] = value.reshape(batch, rows, *self.shapes[name])
        return terms, -(multiplier*self.rhs[:, None]).sum(-1)


@beartype
def constraints(graph, inputs, cache, settings):
    # Initialize fixed-width histories and expose their inequality through the shared beta optimizer.
    cache.resources = cache.resources | {'split_support': {}}
    names = tuple(dict.fromkeys(name for node in graph.nodes for name in node.operator.branch_inputs(node.parents)))
    if not names or settings.search_depth == 0:
        return ()
    if ('split', 'node') not in cache.tensors:
        return ()
    occupied = (cache.tensors['split', 'sign'] != 0).any(0).nonzero().flatten()
    if not occupied.numel():
        return ()
    slots = int(occupied[-1])+1
    tensors = {key[1]: value[:, :slots] for key, value in cache.tensors.items() if key[0] == 'split'}
    active = tensors['node'][tensors['sign'] != 0].unique().tolist()
    shapes = {names[index]: cache.tensors['lower', names[index]].shape[1:] for index in active}
    ordinary = SplitConstraint(names, shapes, tensors)
    result = strategies.resolve(settings.split_constraint_strategy)(graph, names, tensors, cache, ordinary)
    cache.resources['split_support'] = {constraint.name: constraint.history_slots for constraint in result}
    return result



@beartype
def initialize(inputs, cache, settings):
    # Reserve activation histories when the selected branching policy requests them.
    prototype = next(iter(inputs.values())).lower
    capacity = settings.split_history_capacity if settings.search_depth is None else min(settings.split_history_capacity, settings.search_depth)
    shape = (prototype.shape[0], capacity)
    cache.tensors['split', 'node'] = torch.full(shape, -1, device=prototype.device, dtype=torch.long)
    cache.tensors['split', 'coordinate'] = torch.zeros(shape, device=prototype.device, dtype=torch.long)
    cache.tensors['split', 'point'] = prototype.new_zeros(shape)
    cache.tensors['split', 'sign'] = prototype.new_zeros(shape)
    cache.tensors['split', 'score'] = prototype.new_zeros(shape)
