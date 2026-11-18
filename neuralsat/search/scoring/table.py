from dataclasses import dataclass
from beartype import beartype
import torch
from ...abstraction.bounding.intervals.bounds import Bounds
from .bias import offset


@beartype
@dataclass
class Candidates:
    # Keep both reference score families aligned with their stable graph node and coordinate identities.
    scores: tuple
    points: torch.Tensor
    layers: torch.Tensor
    coordinates: torch.Tensor
    names: tuple


@beartype
def collect(graph, batch):
    # Collect operator-provided primary and backup scores without application-specific graph traversal.
    cache = batch.cache.tensors
    names = tuple(dict.fromkeys(name for node in graph.nodes for name in node.operator.branch_inputs(node.parents)))
    prototype = batch.tensors['bound',]
    empty = prototype.new_empty((len(batch), 0))
    biases = {name: torch.zeros_like(value.lower) for name, value in batch.inputs.items()}
    scores, points, layers, coordinates = [[], []], [], [], []
    for node in graph.nodes:
        output = Bounds(cache['lower', node.name], cache['upper', node.name])
        biases[node.name] = offset(node.operator, output, tuple(biases[parent] for parent in node.parents))
        for name in node.operator.branch_inputs(node.parents):
            value = Bounds(cache['lower', name], cache['upper', name])
            wedges = [value for key, value in cache.items() if key[0] == 'wedge' and key[2] == node.name]
            families, point = node.operator.branch_scores(value, wedges, biases[name], cache.get(('row_active',)))
            for family, score in zip(scores, families, strict=True):
                family.append(score.unsqueeze(-1).flatten(1))
            points.append(point.unsqueeze(-1).flatten(1))
            width = point[0].numel()
            layers.extend([names.index(name)]*width)
            coordinates.extend(range(width))
    return Candidates(tuple(torch.cat(family, 1) if family else empty for family in scores),
                      torch.cat(points, 1) if points else empty,
                      torch.tensor(layers, device=prototype.device, dtype=torch.long),
                      torch.tensor(coordinates, device=prototype.device, dtype=torch.long), names)
