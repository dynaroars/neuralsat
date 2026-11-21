from beartype import beartype
from ....common.registry import Registry
from .phase_slopes import negative_slope
from .phase_relation import PhaseRelation


strategies = Registry('activation split constraints')


@strategies.register('sign')
@beartype
def sign(graph, names, tensors, cache, ordinary):
    # Preserve the established preactivation sign constraints without extra affine relations.
    return (ordinary,)


@strategies.register('affine_phase')
@beartype
def affine_phase(graph, names, tensors, cache, ordinary):
    # Add every registered exact consumer relation implied by the retained split histories.
    result = [ordinary]
    identifiers = {name: index for index, name in enumerate(names)}
    for node in graph.nodes:
        if len(node.parents) != 1 or node.parents[0] not in identifiers:
            continue
        parent = node.parents[0]
        if identifiers[parent] not in ordinary.identifiers:
            continue
        negative = negative_slope(node.operator, cache.tensors['lower', parent])
        if negative is not None:
            result.append(PhaseRelation(parent, node.name, identifiers[parent], tensors, negative))
    return tuple(result)
